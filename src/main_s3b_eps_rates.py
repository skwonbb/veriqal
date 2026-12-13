"""False positive and detection rates with f or D at other eps (Sec. VI-D).
Usage: python src/main_s3b_eps_rates.py <cdir> <exact prefix> <approx prefix> <out.json>
"""
import json
import sys
import time

import numpy as np

import hwm
import main_sim as M
from main_s3b import raw_at

N = 50000

if __name__ == "__main__":
    cdir, s1, s3b, out = sys.argv[1:5]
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
    f1, D1 = hwm.pauli_fD(circ, reg, ca, M.EPS_F, eps_grad=M.EPS_D)[:2]
    mu = hwm.readout_apply(raw_at(circ, reg, ca, hwm.nominal(reg), M.EPS_DEV), reg, ca)
    W = M.products(reg, circ, ca)
    S = M.shot_cov(st, mu, dict(zip(W, M.measured_products(circ, reg, ca, W, M.EPS_COV))))
    fat = lambda e: hwm.readout_apply(raw_at(circ, reg, ca, hwm.nominal(reg), e), reg, ca)
    variants = {"main": (f1, D1),
                "f_0": (fat(0.0), D1), "f_1e-04": (fat(1e-4), D1), "f_1e-03": (fat(1e-3), D1),
                "D_0": (f1, hwm.pauli_fD(circ, reg, ca, 0.0)[1]),
                "D_1e-05": (f1, hwm.pauli_fD(circ, reg, ca, M.EPS_F, eps_grad=1e-5)[1]),
                "D_1e-03": (f1, hwm.pauli_fD(circ, reg, ca, M.EPS_F, eps_grad=1e-3)[1])}
    s_tr = z["s_train"]
    tests = {k: M.test_rng(key, N, k).multinomial(N, z[f"p_{k}"] / z[f"p_{k}"].sum(),
                                                   size=1000 if k == "compliant" else 100) @ Xk[k] / N
             for k in M.TESTS}
    Lc = np.linalg.cholesky(S / N)
    res = {"cdir": cdir, "N": N}
    for name, (f, D) in variants.items():
        g = np.random.default_rng([7] + key + [N])
        noise = lambda T: g.normal(size=(T, len(st))) @ Lc.T
        m_cal = np.clip(f + noise(1000), -1, 1)
        m_tr = np.clip(f + (1 - s_tr) @ D + noise(len(s_tr)), -1, 1)
        res[name] = M.summary(M.detect(f, D, N, m_cal, m_tr, tests), tests)
        res[name]["f_err"] = float(np.abs(f - z["f"]).max())
        res[name]["D_err"] = float(np.abs(D - z["D"]).max())
    ref = json.load(open(f"{s3b}.json"))["shots"][str(N)]["approx"]
    assert all(res["main"][k]["JM"] == ref[k]["JM"] for k in M.TESTS), (res["main"], ref)
    res["time"] = time.perf_counter() - t0
    json.dump(res, open(out, "w"))
    print(json.dumps({k: (v["compliant"]["JM"] if isinstance(v, dict) and "compliant" in v else v)
                      for k, v in res.items()}), flush=True)
