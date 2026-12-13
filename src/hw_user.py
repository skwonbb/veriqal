import csv
import os

import numpy as np


STAGES = ["none", "1q gate", "2q gate", "readout", "readout asymmetry", "T1 T2", "static ZZ", "initialization"]


def base(d, meta, dev, cal):
    key = {"before": dev, "submit": dev + "_submit", "run": dev + "_run"}[cal]
    return os.path.join(d, os.path.basename(meta["calibration"][key]["base"]))


def values(b, qubits, edges):
    qrows = {int(r["qubit"]): r for r in csv.DictReader(open(f"{b}_qubits.csv"))}
    erows = {tuple(sorted((int(r["q0"]), int(r["q1"])))): r for r in csv.DictReader(open(f"{b}_edges.csv"))}
    q = lambda k: np.array([float(qrows[p][k]) for p in qubits])
    e = lambda k: np.array([float(erows[tuple(sorted((qubits[a], qubits[c])))][k]) for a, c in edges])
    ro, T1 = q("readout_error"), q("T1")
    return {"qubits": list(qubits), "edges": list(edges), "e1": q("sx_error"), "ex": q("x_error"),
            "e2": e("cz_error"), "ro": ro, "ra": np.nan_to_num(q("prob_meas1_prep0")) / ro,
            "rb": np.nan_to_num(q("prob_meas0_prep1")) / ro, "T1": T1, "T2": np.minimum(q("T2"), 2 * T1),
            "init": np.nan_to_num(q("init_error")), "zz": e("zz_hz"), "dsx": q("sx_duration"), "dx": q("x_duration"),
            "dcz": e("cz_duration")}


def stage(c, k):
    s = dict(c)
    n, E = len(c["e1"]), len(c["e2"])
    if k < 1:
        s["e1"], s["ex"] = np.zeros(n), np.zeros(n)
    if k < 2:
        s["e2"] = np.zeros(E)
    if k < 3:
        s["ro"] = np.zeros(n)
    if k < 4:
        s["ra"], s["rb"] = np.ones(n), np.ones(n)
    if k < 5:
        s["T1"], s["T2"] = np.full(n, 1e12), np.full(n, 1e12)
    if k < 6:
        s["zz"] = np.zeros(E)
    if k < 7:
        s["init"] = np.zeros(n)
    return s
