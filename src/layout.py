import numpy as np
from qiskit import transpile

import hwm

BASE = {"boston": "data/calibration/ibm_boston_20261027_2040",
        "fez": "data/calibration/ibm_fez_20261027_2256",
        "pittsburgh": "data/calibration/ibm_pittsburgh_20261027_2256"}


def b1_best(base, ph, circ, top=5):
    import csv
    import json
    import rustworkx as rx
    thr = json.load(open(f"{base}_regions.json"))["broken_threshold"]
    ok = {int(r["qubit"]) for r in csv.DictReader(open(f"{base}_qubits.csv"))
          if all(r[k] not in ("", "nan") for k in ("T1", "T2", "sx_error", "readout_error"))
          and float(r["sx_error"]) < thr and float(r["readout_error"]) < thr}
    adj = {}
    for r in csv.DictReader(open(f"{base}_edges.csv")):
        a, b = int(r["q0"]), int(r["q1"])
        if a in ok and b in ok and float(r["cz_error"]) < thr:
            adj.setdefault(a, set()).add(b)
            adj.setdefault(b, set()).add(a)

    def connected(qs):
        g = rx.PyGraph()
        loc = {p: i for i, p in enumerate(qs)}
        g.add_nodes_from(qs)
        g.add_edges_from_no_data([(loc[a], loc[b]) for a in qs for b in adj.get(a, ()) if b in loc and a < b])
        return rx.is_connected(g)

    border = sorted({u for p in ph for u in adj.get(p, ()) if u not in ph})
    cand = [[u if p == q else p for p in ph] for q in ph for u in border if connected([u if p == q else p for p in ph])]
    n = len(ph)
    scr = []
    for qs in cand:
        reg_t, _ = hwm.load_region(base, n, qubits=qs)
        out = transpile(circ, basis_gates=hwm.HW_BASIS, coupling_map=reg_t.coupling(), optimization_level=3, seed_transpiler=0)
        scr.append(((n2q(out), out.depth(lambda x: x.operation.num_qubits == 2)), qs))
    scr.sort(key=lambda x: x[0])
    best = None
    for _, qs in scr[:top]:
        reg_t, c_t = hwm.load_region(base, n, qubits=qs)
        out, fl = recompile(circ, reg_t, c_t=c_t)
        key = (n2q(out), out.depth(lambda x: x.operation.num_qubits == 2))
        if best is None or key < best[0]:
            best = (key, reg_t, c_t, out, fl)
    return best[1:], len(cand)


def usable(base):
    import csv
    import json
    import rustworkx as rx
    thr = json.load(open(f"{base}_regions.json"))["broken_threshold"]
    ok = sorted(int(r["qubit"]) for r in csv.DictReader(open(f"{base}_qubits.csv"))
                if all(r[k] not in ("", "nan") for k in ("T1", "T2", "sx_error", "readout_error"))
                and float(r["sx_error"]) < thr and float(r["readout_error"]) < thr)
    loc = {p: i for i, p in enumerate(ok)}
    g = rx.PyGraph()
    g.add_nodes_from(ok)
    for r in csv.DictReader(open(f"{base}_edges.csv")):
        a, b = int(r["q0"]), int(r["q1"])
        if a in loc and b in loc and r["cz_error"] not in ("", "nan") and float(r["cz_error"]) < thr:
            g.add_edge(loc[a], loc[b], None)
    return sorted(ok[i] for i in max(rx.connected_components(g), key=len))


def fill_values(base):
    import csv
    import json
    thr = json.load(open(f"{base}_regions.json"))["broken_threshold"]
    q = list(csv.DictReader(open(f"{base}_qubits.csv")))
    e = [r for r in csv.DictReader(open(f"{base}_edges.csv")) if r["cz_error"] not in ("", "nan") and float(r["cz_error"]) < thr]
    num = lambda rows, k: [float(r[k]) for r in rows if r[k] not in ("", "nan")]
    return {"zz": float(np.median(num(e, "zz_hz"))), "init": float(np.median(num(q, "init_error")))}


def fake_device(name, thr=0.2, fill=None):
    import rustworkx as rx
    from qiskit_ibm_runtime import fake_provider
    b = getattr(fake_provider, name)()
    t = b.target
    g2 = "cz" if "cz" in t.operation_names else "ecr"
    ok = [q for q in range(b.num_qubits) if t["sx"][(q,)].error < thr and t["measure"][(q,)].error < thr
          and t.qubit_properties[q].t1 and t.qubit_properties[q].t2]
    loc = {p: i for i, p in enumerate(ok)}
    dirs = [(a, c) for (a, c), p in t[g2].items() if a in loc and c in loc and p.error is not None and p.error < thr]
    g = rx.PyGraph()
    g.add_nodes_from(ok)
    g.add_edges_from_no_data([(loc[a], loc[c]) for a, c in dirs])
    ph = sorted(ok[i] for i in max(rx.connected_components(g), key=len))
    loc = {p: i for i, p in enumerate(ph)}
    dirs = [(loc[a], loc[c]) for a, c in dirs if a in loc and c in loc]
    reg = hwm.Region(ph, sorted({tuple(sorted(e)) for e in dirs}), directed=dirs if g2 == "ecr" else None)
    c = hwm.snapshot(b, reg)
    if fill:
        c["zz"] = np.full(len(reg.edges), fill["zz"])
        c["init"] = np.full(len(reg.qubits), fill["init"])
    return reg, c


def scaled(c, which, q):
    c = dict(c)
    if which == "c1":
        c["T1"], c["T2"] = c["T1"].copy(), c["T2"].copy()
        c["T1"][q] /= 3
        c["T2"][q] /= 3
    elif which == "c2":
        c["ro"] = c["ro"].copy()
        c["ro"][q] *= 3
    else:
        for k in ("e1", "ex", "e2", "ro", "init", "zz"):
            c[k] = c[k] * 1.3
        c["T1"], c["T2"] = c["T1"] / 1.3, c["T2"] / 1.3
    return c


def shrink(circ_t, reg_t, c_t, fl):
    from qiskit import QuantumCircuit
    used = sorted({circ_t.find_bit(q).index for x in circ_t.data for q in x.qubits} | set(fl))
    loc = {u: i for i, u in enumerate(used)}
    out = QuantumCircuit(len(used))
    out.global_phase = circ_t.global_phase
    for x in circ_t.data:
        out.append(x.operation, [loc[circ_t.find_bit(q).index] for q in x.qubits])
    keep = [k for k, (a, b) in enumerate(reg_t.edges) if a in loc and b in loc]
    edges = [(loc[reg_t.edges[k][0]], loc[reg_t.edges[k][1]]) for k in keep]
    dirs = None if reg_t.directed is None else [(loc[a], loc[b]) for a, b in reg_t.directed if a in loc and b in loc]
    reg = hwm.Region([reg_t.qubits[u] for u in used], edges, directed=dirs)
    c = dict(c_t)
    for k in ("e1", "ex", "ro", "ra", "rb", "T1", "T2", "init", "dsx", "dx"):
        c[k] = np.asarray(c_t[k])[used]
    for k in ("e2", "zz", "dcz"):
        c[k] = np.asarray(c_t[k])[keep]
    c["qubits"], c["edges"] = reg.qubits, reg.edges
    return out, reg, c, [loc[p] for p in fl]


def n2q(out):
    return sum(1 for x in out.data if x.operation.num_qubits == 2)


def cal_target(reg, c):
    from qiskit.circuit import Measure, Parameter
    from qiskit.circuit.library import CZGate, ECRGate, RZGate, SXGate, XGate
    from qiskit.transpiler import InstructionProperties, Target
    t = Target(num_qubits=reg.n)
    one = lambda e, d: {(q,): InstructionProperties(error=float(e[q]), duration=float(d[q])) for q in range(reg.n)}
    t.add_instruction(SXGate(), one(c["e1"], c["dsx"]))
    t.add_instruction(XGate(), one(c["ex"], c["dx"]))
    t.add_instruction(RZGate(Parameter("t")), {(q,): InstructionProperties(error=0.0, duration=0.0) for q in range(reg.n)})
    t.add_instruction(Measure(), {(q,): InstructionProperties(error=float(c["ro"][q])) for q in range(reg.n)})
    pairs = reg.directed if reg.directed is not None else reg.edges + [(b, a) for a, b in reg.edges]
    k = {tuple(sorted(e)): i for i, e in enumerate(reg.edges)}
    t.add_instruction(ECRGate() if reg.directed is not None else CZGate(),
                      {(a, b): InstructionProperties(error=float(c["e2"][k[tuple(sorted((a, b)))]]),
                                                     duration=float(c["dcz"][k[tuple(sorted((a, b)))]])) for a, b in pairs})
    return t


def recompile(circ, reg_t, seeds=20, basis=hwm.HW_BASIS, c_t=None):
    best = None
    tgt = cal_target(reg_t, c_t) if c_t is not None else None
    for sd in range(seeds):
        if tgt is not None:
            out = transpile(circ, target=tgt, optimization_level=3, seed_transpiler=sd)
        else:
            out = transpile(circ, basis_gates=basis, coupling_map=reg_t.coupling(), optimization_level=3, seed_transpiler=sd)
        key = (n2q(out), out.depth(lambda x: x.operation.num_qubits == 2))
        if best is None or key < best[0]:
            best = (key, out)
    return best[1], best[1].layout.final_index_layout()
