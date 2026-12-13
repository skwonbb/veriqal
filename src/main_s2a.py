"""Design choices, all pairs and better-than-public runs with the approximate detector (Sec. VI-B, VI-C).
Usage: python src/main_s2a.py <cdir> <tau> <exact prefix> <approx prefix> <out prefix>
"""
import json
import sys
import time

import numpy as np
from sklearn.preprocessing import StandardScaler

import hwm
import main_sim as M
from main_better import CASES, N_RUN, settings
from main_s2 import N_VIOL_TRAIN, fit, logistic, mlp, oneclass, range_score, second
from main_s3b import raw_at


def measured(raw, st, c, ro_scale=None):
    e = np.minimum(0.5, c["ro"] * (1.0 if ro_scale is None else ro_scale))
    a, b = c["ra"] * e, c["rb"] * e
    al, be = 1 - a - b, b - a
    single = {s[0]: raw[i] for i, s in enumerate(st) if len(s) == 1}
    out = np.empty(len(raw))
    for i, s in enumerate(st):
        if len(s) == 1:
            out[i] = al[s[0]] * raw[i] + be[s[0]]
        else:
            u, v = s
            out[i] = al[u] * al[v] * raw[i] + al[u] * be[v] * single[u] + be[u] * al[v] * single[v] + be[u] * be[v]
    return out


def fD_of(circ, reg, c, st):
    raw, graw, _ = hwm.pauli_fD(circ, reg, c, M.EPS_F, eps_grad=M.EPS_D, stats=st)
    K, n = graw.shape[1], reg.n
    f = measured(raw, st, c)
    single = {s[0]: i for i, s in enumerate(st) if len(s) == 1}
    e = np.minimum(0.5, c["ro"])
    a_, b_ = c["ra"] * e, c["rb"] * e
    al, be = 1 - a_ - b_, b_ - a_
    D = np.zeros((K + n, len(st)))
    for i, s in enumerate(st):
        if len(s) == 1:
            D[:K, i] = -al[s[0]] * graw[i]
        else:
            u, v = s
            D[:K, i] = -(al[u] * al[v] * graw[i] + al[u] * be[v] * graw[single[u]] + be[u] * al[v] * graw[single[v]])
    for q in range(n):
        rp, rm = np.ones(n), np.ones(n)
        rp[q], rm[q] = 1 + 1e-5, 1 - 1e-5
        D[K + q] = -(measured(raw, st, c, rp) - measured(raw, st, c, rm)) / 2e-5
    return f, D


def products_of(circ, reg, c, st):
    els = hwm.elements(circ, reg, c)
    cq = [{q for i in hwm.gate_cone(els, s) for q in els[i][0]} for s in st]
    known = set(st)
    W = set()
    for a in range(len(st)):
        for b in range(a + 1, len(st)):
            if cq[a] & cq[b]:
                w = tuple(sorted(set(st[a]) ^ set(st[b])))
                if w and w not in known:
                    W.add(w)
    return sorted(W)


def user(circ, reg, c, st, mu):
    f, D = fD_of(circ, reg, c, st)
    W = products_of(circ, reg, c, st)
    S = M.shot_cov(st, mu, dict(zip(W, M.measured_products(circ, reg, c, W, M.EPS_COV))))
    return f, D, S


def synth(g, f, D, S, N, s_tr):
    Lc = np.linalg.cholesky(S / N)
    noise = lambda T: g.normal(size=(T, len(f))) @ Lc.T
    return np.clip(f + noise(1000), -1, 1), np.clip(f + (1 - s_tr) @ D + noise(len(s_tr)), -1, 1)


def run(cdir, tau, s1, s3b):
    meta, reg, c, circs = M.load(cdir)
    fi = ["qml_linear", "qml", "random_linear", "random"].index(meta["family"])
    key = [fi, meta["n"], meta["L"], meta["circuit"], int(round(tau * 100))]
    n, K = reg.n, hwm.layout(reg)["K"]
    st = hwm.stat_list(reg)
    st_all = [(q,) for q in range(n)] + [(a, b) for a in range(n) for b in range(a + 1, n)]
    ca = M.allow(c, tau)
    circ = circs["promise"]
    z = np.load(f"{s1}_probs.npz")
    s1res, s3res = json.load(open(f"{s1}.json")), json.load(open(f"{s3b}.json"))
    names = M.TESTS
    Xk = {}
    for k in names:
        if k in M.TARGETS:
            rt, _ = M.target(meta, k)
            lay = meta["targets"][k]["layout"]
            Xk[k] = {"main": M.signs_of(rt.n, M.mapped(st, lay)), "all": M.signs_of(rt.n, M.mapped(st_all, lay))}
        else:
            Xk[k] = {"main": hwm.signs(reg), "all": M.signs_of(n, st_all)}
    X = hwm.signs(reg)
    t0 = time.perf_counter()
    f1, D1 = hwm.pauli_fD(circ, reg, ca, M.EPS_F, eps_grad=M.EPS_D)[:2]
    fg, Dg = fD_of(circ, reg, ca, st)
    assert np.abs(fg - f1).max() < 1e-12 and np.abs(Dg - D1).max() < 1e-9
    assert products_of(circ, reg, ca, st) == M.products(reg, circ, ca)
    mu = hwm.readout_apply(raw_at(circ, reg, ca, hwm.nominal(reg), M.EPS_DEV), reg, ca)
    W = M.products(reg, circ, ca)
    S = M.shot_cov(st, mu, dict(zip(W, M.measured_products(circ, reg, ca, W, M.EPS_COV))))
    mu_all = measured(M.raw_pauli(circ, reg, ca, st_all, M.EPS_DEV), st_all, ca)
    fa, Da, Sa = user(circ, reg, ca, st_all, mu_all)
    rng = np.random.default_rng([5] + key)
    sv = rng.uniform(0, 1, (N_VIOL_TRAIN, K + n))
    for i in range(N_VIOL_TRAIN):
        bad = rng.choice(K + n, rng.integers(1, 5), replace=False)
        sv[i, bad] = rng.uniform(1.2, 5, len(bad))
    dist = {}
    for i, case in enumerate(CASES):
        Sb = settings(np.random.default_rng([5] + key + [i]), case, K + n)
        dist[case] = M.probs_batch(circ, reg, ca, Sb[:, :K], Sb[:, K:])
    t_user = time.perf_counter() - t0
    s_tr = z["s_train"]
    res = {"meta": {"cdir": cdir, "tau": tau, "n_stats": len(st), "n_stats_all": len(st_all), "K": K + n,
                    "time_user": t_user}, "truth": s1res["truth"], "shots": {}}
    better = {"meta": {"cdir": cdir, "tau": tau}, "shots": {}}
    for N in M.SHOTS:
        cnt = {k: M.test_rng(key, N, k).multinomial(N, z[f"p_{k}"] / z[f"p_{k}"].sum(),
                                                    size=1000 if k == "compliant" else 100) for k in names}
        tests = {k: cnt[k] @ Xk[k]["main"] / N for k in names}
        tests_all = {k: cnt[k] @ Xk[k]["all"] / N for k in names}
        m_cal, m_tr = synth(np.random.default_rng([7] + key + [N]), f1, D1, S, N, s_tr)
        a = M.detect(f1, D1, N, m_cal, m_tr, tests)
        out = {"main": M.summary(a, tests)}
        assert out["main"] == s3res["shots"][str(N)]["approx"], N
        ca_, ta_ = synth(np.random.default_rng([9] + key + [N]), fa, Da, Sa, N, s_tr)
        out["all_pairs"] = M.summary(M.detect(fa, Da, N, ca_, ta_, tests_all), tests_all)
        out["difference_D"] = s3res["shots"][str(N)]["corr"]
        rc = {"cal": range_score(f1, D1, m_cal, N), **{k: range_score(f1, D1, v, N) for k, v in tests.items()}}
        out["range_check"] = second(rc, a, "M", tests)
        g = np.random.default_rng([8] + key + [N])
        vi = np.clip(f1 + (1 - sv) @ D1 + g.normal(size=(N_VIOL_TRAIN, len(st))) @ np.linalg.cholesky(S / N).T, -1, 1)
        F = lambda mm: np.array([M.features(f1, D1, x, N) for x in mm])
        Ftr, Fvi, Fc = F(m_tr), F(vi), F(m_cal)
        Ft = {k: F(v) for k, v in tests.items()}
        for name, (pr, o) in oneclass(Ftr, Fvi, Fc, Ft, a, tests).items():
            out[name] = o
        Xtr = np.vstack([Ftr, Fvi])
        y = np.r_[np.zeros(len(Ftr)), np.ones(len(Fvi))]
        sc = StandardScaler().fit(Xtr)
        Fcal, Fte = sc.transform(Fc), {k: sc.transform(v) for k, v in Ft.items()}
        for name, make, grid in (("logistic", logistic, (0.01, 0.1, 1, 10)), ("mlp", mlp, (1e-4, 1e-3, 1e-2))):
            ts = time.perf_counter()
            model, hp = fit(make, grid, sc.transform(Xtr), y, 0)
            pr = {"cal": model.predict_proba(Fcal)[:, 1], **{k: model.predict_proba(v)[:, 1] for k, v in Fte.items()}}
            out[name] = {"hp": hp, "time_fit": time.perf_counter() - ts, **second(pr, a, "J", tests)}
        res["shots"][N] = out
        tb = {}
        for i, case in enumerate(CASES):
            rt = np.random.default_rng([6] + key + [N, i])
            P = dist[case]
            tb[case] = (M.sample(rt, P[0], X, N, N_RUN) if len(P) == 1
                        else np.array([M.sample(rt, p, X, N, 1)[0] for p in P]))
        ab = M.detect(f1, D1, N, m_cal, m_tr, tb)
        assert np.isclose(ab["thr_JM"], a["thr_JM"]), N
        better["shots"][N] = M.summary(ab, tb)
    return res, better


if __name__ == "__main__":
    t0 = time.perf_counter()
    res, better = run(sys.argv[1], float(sys.argv[2]), sys.argv[3], sys.argv[4])
    res["meta"]["time"] = better["meta"]["time"] = time.perf_counter() - t0
    json.dump(res, open(f"{sys.argv[5]}.json", "w"))
    json.dump(better, open(f"{sys.argv[5]}_better.json", "w"))
    print(json.dumps(res["meta"]), flush=True)
