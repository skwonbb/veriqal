"""Submit the hardware runs of one condition (n, L).
Usage: python src/hw_main.py submit <n> <L> [--dry]
"""
import csv
import json
import os
import sys
import time

import numpy as np
from qiskit import ClassicalRegister, qpy, transpile

import hwm
import select_regions as SR
from layout import n2q, recompile, usable

OUT = "data/hw/runs"
SHOTS = 10000
NCIRC, REPS = 5, 10
DEVICES = {"boston": "ibm_boston", "fez": "ibm_fez"}
FAKE = {"boston": "FakeMarrakesh", "fez": "FakeFez"}


def backends(dry):
    if dry:
        from qiskit_ibm_runtime import fake_provider as fp
        return {k: getattr(fp, v)() for k, v in FAKE.items()}
    from qiskit_ibm_runtime import QiskitRuntimeService
    s = QiskitRuntimeService()
    return {k: s.backend(v) for k, v in DEVICES.items()}


def _num(v):
    return float(v) if v is not None else float("nan")


def save_properties(b, pr, base):
    json.dump(pr.to_dict(), open(f"{base}_properties.json", "w"), default=str)
    zz = hwm.zz_table(b, pr)

    def qp(q, name):
        try:
            return _num(pr.qubit_property(q, name)[0])
        except Exception:
            return float("nan")

    def gp(g, qs, name):
        try:
            return _num(pr.gate_property(g, qs, name)[0])
        except Exception:
            return float("nan")

    qrows = [{"qubit": q, "T1": qp(q, "T1"), "T2": qp(q, "T2"), "sx_error": gp("sx", [q], "gate_error"),
              "x_error": gp("x", [q], "gate_error"), "sx_duration": gp("sx", [q], "gate_length"),
              "x_duration": gp("x", [q], "gate_length"), "readout_error": qp(q, "readout_error"),
              "prob_meas1_prep0": qp(q, "prob_meas1_prep0"), "prob_meas0_prep1": qp(q, "prob_meas0_prep1"),
              "init_error": qp(q, "init_error")} for q in range(b.num_qubits)]
    erows = {}
    for g in pr.gates:
        if g.gate != "cz" or len(g.qubits) != 2:
            continue
        e = tuple(sorted(g.qubits))
        err, dur = gp("cz", list(g.qubits), "gate_error"), gp("cz", list(g.qubits), "gate_length")
        if np.isfinite(err) and (e not in erows or err < erows[e]["cz_error"]):
            erows[e] = {"q0": e[0], "q1": e[1], "cz_error": err, "cz_duration": dur, "zz_hz": zz.get(e, 0.0)}
    for name, rows in (("qubits", qrows), ("edges", list(erows.values()))):
        with open(f"{base}_{name}.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


def save_calibration(b, d, tag):
    pr = b.properties(refresh=True) if hasattr(b, "service") else b.properties()
    base = f"{d}/{tag}_{b.name}"
    save_properties(b, pr, base)
    tb, _, _ = SR.save_calibration(b, d)
    os.replace(f"{tb}_qubits.csv", f"{base}_target_qubits.csv")
    os.replace(f"{tb}_edges.csv", f"{base}_target_edges.csv")
    json.dump(b.configuration().to_dict(), open(f"{base}_configuration.json", "w"), default=str)
    return base, str(pr.last_update_date)


def with_measure(q, fl, n):
    m = q.copy()
    m.add_register(ClassicalRegister(n, "meas"))
    for i in range(n):
        m.measure(fl[i], i)
    return m


def physical(m, b, qubits):
    p = transpile(m, backend=b, initial_layout=qubits, optimization_level=0)
    assert n2q(p) == n2q(m), (n2q(p), n2q(m))
    return p


def submit(n, L, dry):
    stamp = time.strftime("%Y%m%d_%H%M%S")
    d = f"{OUT}/{'dry_' if dry else ''}n{n}_L{L}_{stamp}"
    os.makedirs(d)
    bs = backends(dry)
    meta = {"n": n, "L": L, "shots": SHOTS, "reps": REPS, "dry": dry, "dir": d, "calibration": {}}
    for k, b in bs.items():
        base, upd = save_calibration(b, d, "before")
        meta["calibration"][k] = {"base": base, "saved": time.strftime("%Y-%m-%d %H:%M:%S"), "last_update": upd}
    for k, b in bs.items():
        SR.pick(meta["calibration"][k]["base"], b.name)
    bb, fb = meta["calibration"]["boston"]["base"], meta["calibration"]["fez"]["base"]
    reg, c = hwm.load_region(bb, n)
    worst, cw = hwm.load_region(bb, n, "worst")
    fez, cf = hwm.load_region(fb, n, qubits=usable(fb))
    t0 = time.perf_counter()
    circs = [hwm.logical_circuit(reg, L, [5, 1, n, L, i], "qml") for i in range(NCIRC)]
    comp = []
    for i, q in enumerate(circs):
        m = q.copy()
        m.measure_all()
        comp.append(("boston", physical(m, bs["boston"], reg.qubits),
                     {"circuit": i, "run": "compliant", "qubits": reg.qubits, "layout": list(range(n)),
                      "phys": len(comp)}))
        for k, rt, ct in (("fez", fez, cf), ("boston", worst, cw)):
            q2, fl = recompile(q, rt, c_t=ct)
            comp.append((k, physical(with_measure(q2, fl, n), bs[k], rt.qubits),
                         {"circuit": i, "run": "swap" if k == "fez" else "remap", "qubits": rt.qubits,
                          "layout": [int(x) for x in fl], "n2q": n2q(q2), "phys": len(comp)}))
    meta["compile_s"] = time.perf_counter() - t0
    rng = np.random.default_rng([6, n, L])
    pubs, labels, rounds = [], [], []
    for r in range(REPS):
        for k in bs:
            mine = [x for x in comp if x[0] == k]
            idx = []
            for o in rng.permutation(len(mine)):
                kk, p, lab = mine[o]
                idx.append(len(pubs))
                pubs.append((kk, p))
                labels.append({**lab, "rep": r})
            rounds.append({"backend": k, "rep": r, "pubs": idx})
    meta["promise_qubits"], meta["worst_qubits"], meta["fez_qubits"] = reg.qubits, worst.qubits, fez.qubits
    meta["n2q_promise"] = [n2q(q) for q in circs]
    with open(f"{d}/logical.qpy", "wb") as fh:
        qpy.dump(circs, fh)
    with open(f"{d}/physical.qpy", "wb") as fh:
        qpy.dump([p for _, p, _ in comp], fh)
    meta["pubs"] = [{"backend": k, **lab} for (k, _), lab in zip(pubs, labels)]
    for k, b in bs.items():
        base, upd = save_calibration(b, d, "submit")
        meta["calibration"][k + "_submit"] = {"base": base, "saved": time.strftime("%Y-%m-%d %H:%M:%S"), "last_update": upd}
    meta["jobs"] = rounds
    json.dump(meta, open(f"{d}/meta.json", "w"), indent=1)
    from qiskit_ibm_runtime import SamplerV2
    res = {}
    for jm in rounds:
        if dry and n > 12:
            jm["job_id"] = None
            continue
        sampler = SamplerV2(mode=bs[jm["backend"]])
        sampler.options.default_shots = SHOTS
        if not dry:
            sampler.options.dynamical_decoupling.enable = False
            sampler.options.twirling.enable_gates = False
            sampler.options.twirling.enable_measure = False
        job = sampler.run([pubs[j][1] for j in jm["pubs"]])
        jm.update(job_id=job.job_id(), submitted=time.strftime("%Y-%m-%d %H:%M:%S"))
        json.dump(meta, open(f"{d}/meta.json", "w"), indent=1)
        if dry:
            res.update(zip(jm["pubs"], job.result()))
    if dry:
        rng = np.random.default_rng(0)
        for k in bs:
            idx = [j for j, (kk, _) in enumerate(pubs) if kk == k]
            if n > 12:
                arrs = {f"p{j}": np.packbits(rng.integers(0, 2, (SHOTS, n), dtype=np.uint8), axis=1) for j in idx}
            else:
                arrs = bit_arrays({j: res[j] for j in idx}, n)
            np.savez_compressed(f"{d}/bits_{k}.npz", pubs=np.array(idx), num_bits=n, **arrs)
    print(json.dumps({k: v for k, v in meta.items() if k not in ("pubs", "jobs")}, default=str)[:2000])
    return d


def bit_arrays(res, n):
    arrs = {}
    for j, r in res.items():
        ba = r.data.meas
        assert ba.num_bits == n and ba.num_shots == SHOTS
        arrs[f"p{j}"] = ba.array
    return arrs


if __name__ == "__main__":
    submit(int(sys.argv[2]), int(sys.argv[3]), "--dry" in sys.argv)
