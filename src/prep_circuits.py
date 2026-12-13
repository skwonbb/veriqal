"""Compile the evaluation circuits: promised circuit and the violation circuits.
Usage: python src/prep_circuits.py data/circuits [workers]
"""
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
from qiskit import qpy

import hwm
from layout import BASE, b1_best, fake_device, fill_values, n2q, recompile, shrink, usable

FAM = ["qml_linear", "qml", "random_linear", "random"]
SCALES = {8: FAM, 50: ["qml", "random"], 100: ["qml", "random"]}
LS = (2, 4, 6)
NCIRC = 5

_dev = {}


def devices(n):
    if n not in _dev:
        d = {}
        for k, dev in (("A1", "pittsburgh"), ("A2", "fez")):
            d[k] = hwm.load_region(BASE[dev], n, qubits=usable(BASE[dev]))
        d["A3"] = fake_device("FakeTorino", fill=fill_values(BASE["fez"]))
        for k, w in (("B2", "median"), ("B3", "worst")):
            d[k] = hwm.load_region(BASE["boston"], n, w)
        _dev[n] = d
    return _dev[n]


def size(q):
    return {"n2q": n2q(q), "depth2q": q.depth(lambda x: x.operation.num_qubits == 2), "depth": q.depth()}


def job(arg):
    out, n, fam, L, i = arg
    path = f"{out}/n{n}/{fam}_L{L}_c{i}"
    if os.path.exists(f"{path}/meta.json"):
        return path, None
    t0 = time.perf_counter()
    os.makedirs(path, exist_ok=True)
    reg, c = hwm.load_region(BASE["boston"], n)
    fi = FAM.index(fam)
    circ = hwm.logical_circuit(reg, L, [0, fi, n, L, i], fam)
    rng = np.random.default_rng([1, fi, n, L, i])
    meta = {"n": n, "family": fam, "L": L, "circuit": i, "seed": [0, fi, n, L, i],
            "c1_qubit": int(rng.integers(n)), "c2_qubit": int(rng.integers(n)), "targets": {}}
    circs = {"promise": (circ, reg, list(range(n)))}
    for k, (rt, ct) in devices(n).items():
        q, fl = recompile(circ, rt, c_t=ct)
        if k.startswith("A"):
            q, rt, ct, fl = shrink(q, rt, ct, fl)
        circs[k] = (q, rt, fl)
    (rt, _, q, fl), nc = b1_best(BASE["boston"], reg.qubits, circ)
    circs["B1"] = (q, rt, fl)
    meta["b1_candidates"] = nc
    for k, (q, rt, fl) in circs.items():
        with open(f"{path}/{k}.qpy", "wb") as f:
            qpy.dump(q, f)
        meta["targets"][k] = {**size(q), "qubits": [int(p) for p in rt.qubits], "edges": [list(map(int, e)) for e in rt.edges],
                              "layout": [int(x) for x in fl]}
    meta["time"] = time.perf_counter() - t0
    json.dump(meta, open(f"{path}/meta.json", "w"))
    return path, meta


def main(out, workers):
    jobs = [(out, n, fam, L, i) for n, fams in SCALES.items() for fam in fams for L in LS for i in range(NCIRC)]
    with Pool(workers) as p:
        for path, meta in p.imap_unordered(job, jobs):
            if meta is None:
                print(f"{path} exists", flush=True)
                continue
            s = "  ".join(f"{k} {v['n2q']}/{v['depth2q']}" for k, v in meta["targets"].items())
            print(f"{path} ({meta['time']:.0f}s): {s}  b1 cand {meta['b1_candidates']}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 6)
