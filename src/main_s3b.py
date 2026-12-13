"""Approximate detector on the 8-qubit test runs (Sec. VI-B, VI-D).
Usage: python src/main_s3b.py <cdir> <tau> <exact prefix> <out prefix>
"""
import json
import sys
import time

import numpy as np

import hwm
import main_sim as M
from propagate import fuse, ptms, run


def raw_at(circ, reg, c, p, eps):
    els = hwm.elements(circ, reg, c)
    cache = {}
    for el in els:
        k = hwm._el_key(el)
        if k not in cache:
            cache[k] = hwm._channel_ptm(*hwm.channel(el, c, p))
    jl = hwm._jl()
    return np.array([run(jl, fuse(ptms(els, hwm.light_cone(els, s), cache), True), reg.n, s, eps)[0]
                     for s in hwm.stat_list(reg)])


def difference_D(circ, reg, c, eps):
    K = hwm.layout(reg)["K"]
    raw = raw_at(circ, reg, c, hwm.nominal(reg), eps)
    f = hwm.readout_apply(raw, reg, c)
    D = np.zeros((K + reg.n, len(f)))
    for k in range(K):
        p = hwm.nominal(reg)
        p[k] = 0.0
        D[k] = hwm.readout_apply(raw_at(circ, reg, c, p, eps), reg, c) - f
    for q in range(reg.n):
        r = np.ones(reg.n)
        r[q] = 0.0
        D[K + q] = hwm.readout_apply(raw, reg, c, r) - f
    return f, D


def run_s3b(cdir, tau, s1):
    meta, reg, c, circs = M.load(cdir)
    fi = ["qml_linear", "qml", "random_linear", "random"].index(meta["family"])
    key = [fi, meta["n"], meta["L"], meta["circuit"], int(round(tau * 100))]
    st = hwm.stat_list(reg)
    ca = M.allow(c, tau)
    circ = circs["promise"]
    z = np.load(f"{s1}_probs.npz")
    s1res = json.load(open(f"{s1}.json"))
    names = M.TESTS
    Xk = {}
    for k in names:
        if k in M.TARGETS:
            rt, _ = M.target(meta, k)
            Xk[k] = M.signs_of(rt.n, M.mapped(st, meta["targets"][k]["layout"]))
        else:
            Xk[k] = hwm.signs(reg)
    t0 = time.perf_counter()
    f0, D0 = hwm.pauli_fD(circ, reg, ca, 0.0)[:2]
    f1, D1 = hwm.pauli_fD(circ, reg, ca, M.EPS_F, eps_grad=M.EPS_D)[:2]
    fd, Dd = difference_D(circ, reg, ca, M.EPS_F)
    mu = hwm.readout_apply(raw_at(circ, reg, ca, hwm.nominal(reg), M.EPS_DEV), reg, ca)
    W = M.products(reg, circ, ca)
    prod = dict(zip(W, M.measured_products(circ, reg, ca, W, M.EPS_COV)))
    S = M.shot_cov(st, mu, prod)
    t_user = time.perf_counter() - t0
    Dh = M.exact_fD(circ, reg, ca, h=1e-5)[1]
    acc = {"f_eps0": float(np.abs(f0 - z["f"]).max()), "D_eps0": float(np.abs(D0 - z["D"]).max()),
           "D_eps0_vs_h1e-5": float(np.abs(D0 - Dh).max()),
           "f_main": float(np.abs(f1 - z["f"]).max()), "D_main": float(np.abs(D1 - z["D"]).max()),
           "f_diff_vs_main": float(np.abs(fd - f1).max()), "D_diff_vs_grad": float(np.abs(Dd - D1).max()),
           "max_abs_D": float(np.abs(z["D"]).max())}
    res = {"meta": {"cdir": cdir, "tau": tau, "n_stats": len(st), "products": len(W), "time_user": t_user},
           "accuracy": acc, "truth": s1res["truth"], "shots": {}}
    s_tr = z["s_train"]
    variants = {"basic": (Dd, "indep"), "corr": (Dd, "corr"), "approx": (D1, "corr")}
    scores = {}
    for N in M.SHOTS:
        tests = {k: M.test_rng(key, N, k).multinomial(N, z[f"p_{k}"] / z[f"p_{k}"].sum(),
                                                       size=1000 if k == "compliant" else 100) @ Xk[k] / N
                 for k in names}
        out = {"exact": s1res["shots"][str(N)]}
        for name, (D, cov) in variants.items():
            g = np.random.default_rng([7] + key + [N])
            Lc = np.linalg.cholesky((S if cov == "corr" else np.diag(np.diag(S))) / N)
            noise = lambda T: g.normal(size=(T, len(st))) @ Lc.T
            m_cal = np.clip(f1 + noise(1000), -1, 1)
            m_tr = np.clip(f1 + (1 - s_tr) @ D + noise(len(s_tr)), -1, 1)
            a = M.detect(f1, D, N, m_cal, m_tr, tests)
            out[name] = M.summary(a, tests)
            scores.update({f"{N}_{name}_{k}": v for k, v in a.items() if k[:2] in ("J_", "M_", "T_")})
        res["shots"][N] = out
    return res, scores


if __name__ == "__main__":
    t0 = time.perf_counter()
    res, scores = run_s3b(sys.argv[1], float(sys.argv[2]), sys.argv[3])
    res["meta"]["time"] = time.perf_counter() - t0
    np.savez_compressed(f"{sys.argv[4]}.npz", **{k: np.asarray(v, np.float32) for k, v in scores.items()})
    json.dump(res, open(f"{sys.argv[4]}.json", "w"))
    print(json.dumps({**res["meta"], **res["accuracy"]}), flush=True)
