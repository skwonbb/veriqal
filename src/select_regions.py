"""Save the calibration of a device as CSV and pick the qubit regions.
Usage: python src/select_regions.py <device> [out_dir]
       python src/select_regions.py pick <base> <device>
"""
import csv
import json
import os
import sys
import time

import numpy as np
from qiskit_ibm_runtime import QiskitRuntimeService

BROKEN = 0.2
SIZES = (8, 50, 100)


def _get(fn):
    try:
        v = fn()
        return float(v) if v is not None else float("nan")
    except Exception:
        return float("nan")


def save_calibration(b, out):
    t, pr = b.target, b.properties()
    stamp = time.strftime("%Y%m%d_%H%M")
    qrows = []
    for q in range(b.num_qubits):
        qp = t.qubit_properties[q]
        qrows.append({"qubit": q, "T1": _get(lambda: qp.t1), "T2": _get(lambda: qp.t2),
                      "sx_error": _get(lambda: t["sx"][(q,)].error), "x_error": _get(lambda: t["x"][(q,)].error),
                      "sx_duration": _get(lambda: t["sx"][(q,)].duration), "x_duration": _get(lambda: t["x"][(q,)].duration),
                      "readout_error": _get(lambda: t["measure"][(q,)].error),
                      "prob_meas1_prep0": _get(lambda: pr.qubit_property(q, "prob_meas1_prep0")[0]),
                      "prob_meas0_prep1": _get(lambda: pr.qubit_property(q, "prob_meas0_prep1")[0]),
                      "init_error": _get(lambda: pr.qubit_property(q, "init_error")[0])})
    import hwm
    zz = hwm.zz_table(b, pr)
    erows = {}
    for (a, c), p in t["cz"].items():
        e = tuple(sorted((a, c)))
        if p is None or p.error is None:
            continue
        if e not in erows or p.error < erows[e]["cz_error"]:
            erows[e] = {"q0": e[0], "q1": e[1], "cz_error": float(p.error), "cz_duration": float(p.duration),
                        "zz_hz": zz.get(e, 0.0)}
    base = f"{out}/{b.name}_{stamp}"
    for name, rows in (("qubits", qrows), ("edges", list(erows.values()))):
        with open(f"{base}_{name}.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    return base, qrows, list(erows.values())


def graph(qrows, erows):
    q = {r["qubit"]: r for r in qrows}
    ok = {k for k, r in q.items() if r["sx_error"] < BROKEN and r["readout_error"] < BROKEN
          and np.isfinite(r["T1"]) and np.isfinite(r["T2"])}
    cz = {(r["q0"], r["q1"]): r["cz_error"] for r in erows if r["cz_error"] < BROKEN and r["q0"] in ok and r["q1"] in ok}
    nb = {}
    for a, c in cz:
        nb.setdefault(a, set()).add(c)
        nb.setdefault(c, set()).add(a)
    return q, cz, nb


def score(reg, q, cz):
    s = set(reg)
    es = [v for (a, c), v in cz.items() if a in s and c in s]
    return float(np.sum(np.log(es)) + sum(np.log(q[v]["sx_error"]) + np.log(q[v]["readout_error"]) for v in reg))


def paths(nb, n):
    out = []

    def dfs(p):
        if len(p) == n:
            if p[0] < p[-1]:
                out.append(list(p))
            return
        for r in nb[p[-1]]:
            if r not in p:
                dfs(p + [r])
    for v in nb:
        dfs([v])
    return out


def grown(nb, cz, n):
    out = {}
    for st in nb:
        reg, fr = [st], [st]
        while fr and len(reg) < n:
            v = fr.pop(0)
            for r in sorted(nb[v], key=lambda r: cz[tuple(sorted((v, r)))]):
                if r not in reg and len(reg) < n:
                    reg.append(r)
                    fr.append(r)
        if len(reg) == n:
            out[tuple(sorted(reg))] = reg
    return list(out.values())


def summary(reg, q, cz):
    s = set(reg)
    es = [v for (a, c), v in cz.items() if a in s and c in s]
    return {"n_qubits": len(reg), "n_edges": len(es), "cz_mean": float(np.mean(es)),
            "sx_mean": float(np.mean([q[v]["sx_error"] for v in reg])),
            "readout_mean": float(np.mean([q[v]["readout_error"] for v in reg])),
            "T1_mean_us": float(np.mean([q[v]["T1"] for v in reg]) * 1e6)}


def load_csv(base):
    rd = lambda name: list(csv.DictReader(open(f"{base}_{name}.csv")))
    qrows = [{k: (int(v) if k == "qubit" else float(v)) for k, v in r.items()} for r in rd("qubits")]
    erows = [{k: (int(v) if k in ("q0", "q1") else float(v)) for k, v in r.items()} for r in rd("edges")]
    return qrows, erows


def pick(base, device):
    qrows, erows = load_csv(base)
    q, cz, nb = graph(qrows, erows)
    res = {"device": device, "calibration": os.path.basename(base), "broken_threshold": BROKEN, "regions": {}}
    print(f"{device}: {len(qrows)} qubits, {len(erows)} couplings, usable {len(nb)} qubits, {len(cz)} couplings")
    for n in SIZES:
        cands = paths(nb, n) if n == 8 else grown(nb, cz, n)
        sc = np.array([score(r, q, cz) for r in cands])
        o = np.argsort(sc)
        sel = {"best": cands[o[0]], "median": cands[o[len(o) // 2]], "worst": cands[o[-1]]}
        res["regions"][str(n)] = {k: {"qubits": [int(v) for v in r], **summary(r, q, cz)} for k, r in sel.items()}
        res["regions"][str(n)]["candidates"] = len(cands)
        print(f"n={n} ({len(cands)} candidates)")
        for k in sel:
            m = res["regions"][str(n)][k]
            print(f"  {k:6s} cz {m['cz_mean'] * 1e3:5.2f}e-3  sx {m['sx_mean'] * 1e4:5.2f}e-4  "
                  f"readout {m['readout_mean'] * 1e3:5.1f}e-3  T1 {m['T1_mean_us']:4.0f}us  edges {m['n_edges']}")
    json.dump(res, open(f"{base}_regions.json", "w"), indent=1)


def main(device, out):
    os.makedirs(out, exist_ok=True)
    b = QiskitRuntimeService().backend(device)
    base, _, _ = save_calibration(b, out)
    pick(base, device)
    print("saved", base + "_{qubits,edges}.csv, _regions.json")


if __name__ == "__main__":
    if sys.argv[1] == "pick":
        pick(sys.argv[2], sys.argv[3])
    else:
        main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "data/calibration")
