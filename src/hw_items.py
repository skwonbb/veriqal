"""Public items and sigma_m on the 8-qubit hardware runs (Sec. VI-F).
Usage: python src/hw_items.py score <dir> <out.npz> [--workers w]
       python src/hw_items.py report <out.npz> [<out.npz> ...]
"""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from qiskit import qpy

import hw_user as H
import hw_score as V
import hwm
import main_sim as M
from hw_shots import bits, per_shot

KS = list(range(1, len(H.STAGES)))


def root(S):
    try:
        return np.linalg.cholesky(S)
    except np.linalg.LinAlgError:
        w, U = np.linalg.eigh(S)
        return U * np.sqrt(np.clip(w, 0, None))


def user(circ, reg, c, key):
    st = hwm.stat_list(reg)
    K = hwm.layout(reg)["K"]
    r = np.random.default_rng([6, 9] + key)
    s_tr = r.uniform(0, 1, (V.N_TRAIN, K + reg.n))
    f, D = hwm.pauli_fD(circ, reg, c, M.EPS_F, eps_grad=M.EPS_D)[:2]
    W = M.products(reg, circ, c)
    S = M.shot_cov(st, f, dict(zip(W, M.measured_products(circ, reg, c, W, M.EPS_COV))))
    Lc = root(S / V.N)
    m_cal = np.clip(f + r.normal(size=(V.N_CAL, len(st))) @ Lc.T, -1, 1)
    m_tr = np.clip(f + (1 - s_tr) @ D + r.normal(size=(V.N_TRAIN, len(st))) @ Lc.T, -1, 1)
    return {"f": f, "D": D, "m_cal": m_cal, "m_tr": m_tr,
            "e_cal": r.normal(size=m_cal.shape), "e_tr": r.normal(size=m_tr.shape)}


def score(d, out, workers):
    meta = json.load(open(f"{d}/meta.json"))
    n, L = meta["n"], meta["L"]
    reg, _ = hwm.load_region(H.base(d, meta, "boston", "before"), n)
    assert [int(q) for q in reg.qubits] == meta["promise_qubits"]
    st = hwm.stat_list(reg)
    with open(f"{d}/logical.qpy", "rb") as fh:
        circs = qpy.load(fh)
    cals, prom, _ = V.calibrations(d, meta)
    order = list(cals)
    comp = [j for j, p in enumerate(meta["pubs"]) if p["run"] == "compliant"]
    real = {}
    for j in np.load(f"{d}/bits_boston.npz")["pubs"]:
        if int(j) in comp:
            real[int(j)] = per_shot(bits(d, meta, int(j)), st).mean(0, dtype=np.float64)
    users, tests, where = {}, {}, {}
    for k in KS:
        for j in comp:
            i, u = meta["pubs"][j]["circuit"], order.index(prom[j])
            key = (k, i, u)
            if key not in users:
                c = H.stage(H.values(cals[prom[j]], reg.qubits, reg.edges), k)
                users[key] = user(circs[i], reg, c, [n, L, i, u, False])
                tests[key] = []
                print(json.dumps({"stage": k, "user": [i, u]}), flush=True)
            where[(k, j)] = (key, len(tests[key]))
            tests[key].append(real[j])
    tests = {k: np.array(v) for k, v in tests.items()}
    tmp = out + ".in.npz"
    np.savez(tmp, users=np.array(users, dtype=object), tests=np.array(tests, dtype=object))
    T = {k: np.zeros((len(V.SIG), len(v))) for k, v in tests.items()}
    thr = {k: np.zeros(len(V.SIG)) for k in tests}
    with ProcessPoolExecutor(workers, initializer=V.init, initargs=(tmp,)) as pool:
        for (k, s), t, sc in pool.map(V.judge, [(k, s) for k in tests for s in V.SIG]):
            a = int(np.searchsorted(V.SIG, s))
            thr[k][a], T[k][a] = t, sc
    os.remove(tmp)
    score_ = np.zeros((len(KS), len(comp), len(V.SIG)))
    thr_ = np.zeros((len(KS), len(comp), len(V.SIG)))
    for y, k in enumerate(KS):
        for x, j in enumerate(comp):
            key, a = where[(k, j)]
            score_[y, x], thr_[y, x] = T[key][:, a], thr[key]
    info = [{"pub": j, "circuit": meta["pubs"][j]["circuit"], "rep": meta["pubs"][j]["rep"], "promise": prom[j]}
            for j in comp]
    np.savez_compressed(out, sig=V.SIG, score=score_, thr=thr_, info=json.dumps(info),
                        meta=json.dumps({"dir": d, "n": n, "L": L, "stages": KS, "items": [H.STAGES[k] for k in KS]}))


def report(path):
    z = np.load(path)
    info, meta = json.loads(str(z["info"])), json.loads(str(z["meta"]))
    S, thr = z["score"], z["thr"]
    sig = np.append(z["sig"], np.inf)
    circ = sorted({d["circuit"] for d in info})
    rows = []
    for y, (k, name) in enumerate(zip(meta["stages"], meta["items"])):
        need = np.array([sig[V.first_pass(S[y, x], thr[y, x])] for x in range(len(info))])
        per_c = [need[[x for x, d in enumerate(info) if d["circuit"] == c]].max() for c in circ]
        rows.append({"cond": f"{meta['n']}q L{meta['L']}", "stage": k, "items": name,
                     "sigma per run median": round(float(np.median(need)), 4),
                     "sigma per circuit": [round(float(v), 4) for v in per_c],
                     "median T/thr sigma0": round(float(np.median(S[y, :, 0] / thr[y, :, 0])), 2)})
    return rows


if __name__ == "__main__":
    a = sys.argv
    if a[1] == "score":
        score(a[2], a[3], int(a[a.index("--workers") + 1]) if "--workers" in a else os.cpu_count())
    else:
        for p in a[2:]:
            for r in report(p):
                print(json.dumps(r), flush=True)
