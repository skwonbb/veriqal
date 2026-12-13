"""Covariance error, false positive and detection rates at other eps of the covariance products (Sec. VI-D).
Usage: python src/main_s3b_cov.py <cdir> <exact prefix> <approx prefix> <out.json> [eps ...]
"""
import json
import sys
import time

import numpy as np

import hwm
import main_sim as M
from main_s3b import raw_at

N = 50000
EPS = {"main": M.EPS_COV, "cov_0": 0.0, "cov_1e-04": 1e-4, "cov_1e-02": 1e-2}

if __name__ == "__main__":
    cdir, s1, s3b, out = sys.argv[1:5]
    if sys.argv[5:]:
        EPS = {"main": M.EPS_COV, **{f"cov_{float(e):.0e}": float(e) for e in sys.argv[5:]}}
    t0 = time.perf_counter()
    meta, reg, c, circs = M.load(cdir)
    fi = ["qml_linear", "qml", "random_linear", "random"].index(meta["family"])
    key = [fi, meta["n"], meta["L"], meta["circuit"], 0]
    st = hwm.stat_list(reg)
    ca = M.allow(c, 0.0)
    circ = circs["promise"]
    z = np.load(f"{s1}_probs.npz")
    Xk = {}
    for k in M.TESTS:
        if k in M.TARGETS:
            rt, _ = M.target(meta, k)
            Xk[k] = M.signs_of(rt.n, M.mapped(st, meta["targets"][k]["layout"]))
        else:
            Xk[k] = hwm.signs(reg)
    f, D = hwm.pauli_fD(circ, reg, ca, M.EPS_F, eps_grad=M.EPS_D)[:2]
    mu = hwm.readout_apply(raw_at(circ, reg, ca, hwm.nominal(reg), M.EPS_DEV), reg, ca)
    W = M.products(reg, circ, ca)
    X, p = Xk["compliant"], z["p_compliant"] / z["p_compliant"].sum()
    m = p @ X
    S_ex = (X * p[:, None]).T @ X - np.outer(m, m)
    S = {}
    for name, e in EPS.items():
        tp = time.perf_counter()
        S[name] = (M.shot_cov(st, mu, dict(zip(W, M.measured_products(circ, reg, ca, W, e)))),
                   time.perf_counter() - tp)
    s_tr = z["s_train"]
    tests = {k: M.test_rng(key, N, k).multinomial(N, z[f"p_{k}"] / z[f"p_{k}"].sum(),
                                                   size=1000 if k == "compliant" else 100) @ Xk[k] / N
             for k in M.TESTS}
    res = {"cdir": cdir, "N": N, "n_products": len(W), "max_abs_cov_exact": float(np.abs(S_ex).max())}
    for name, (Sv, tc) in S.items():
        try:
            Lc = np.linalg.cholesky(Sv / N)
        except np.linalg.LinAlgError:
            res[name] = {"not_pd": True, "cov_err": float(np.abs(Sv - S_ex).max()), "time_products": tc,
                         "min_eig": float(np.linalg.eigvalsh(Sv).min())}
            continue
        g = np.random.default_rng([7] + key + [N])
        noise = lambda T: g.normal(size=(T, len(st))) @ Lc.T
        m_cal = np.clip(f + noise(1000), -1, 1)
        m_tr = np.clip(f + (1 - s_tr) @ D + noise(len(s_tr)), -1, 1)
        res[name] = M.summary(M.detect(f, D, N, m_cal, m_tr, tests), tests)
        res[name]["cov_err"] = float(np.abs(Sv - S_ex).max())
        if "cov_0" in S:
            res[name]["cov_err_eps0"] = float(np.abs(Sv - S["cov_0"][0]).max())
        res[name]["time_products"] = tc
    ref = json.load(open(f"{s3b}.json"))["shots"][str(N)]["approx"]
    assert all(res["main"][k]["JM"] == ref[k]["JM"] for k in M.TESTS), (res["main"], ref)
    res["time"] = time.perf_counter() - t0
    json.dump(res, open(out, "w"))
    print(json.dumps({k: (v["compliant"]["JM"] if isinstance(v, dict) and "compliant" in v else v)
                      for k, v in res.items()}), flush=True)
