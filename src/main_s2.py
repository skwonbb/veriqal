"""Design choices with the exact detector (Sec. VI-C).
Usage: python src/main_s2.py <cdir> <tau> <exact prefix> <out prefix>
"""
import json
import sys
import time

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

import hwm
import main_sim as M

N_VIOL_TRAIN = 1000


def grid_probs(circ, reg, c):
    K, n, h = hwm.layout(reg)["K"], reg.n, 1e-3
    S = np.ones((1 + 3 * (K + n), K + n))
    for k in range(K + n):
        S[1 + 3 * k, k], S[2 + 3 * k, k], S[3 + 3 * k, k] = 1 + h, 1 - h, 0.0
    P = M.probs_batch(circ, reg, c, S[:, :K], S[:, K:])
    return P, h


def fD(P, h, X):
    v = P @ X
    f = v[0]
    return f, -(v[1::3] - v[2::3]) / (2 * h), v[3::3] - f


def range_score(f, D, m, shots):
    sig = np.sqrt(np.clip(1 - m ** 2, 1e-4, None) / shots)
    lo, hi = f + np.minimum(D, 0).sum(0), f + np.maximum(D, 0).sum(0)
    return (np.maximum(np.maximum(lo - m, m - hi), 0) / sig).max(1)


def fit(make, grid, X, y, seed):
    Xtr, Xva, ytr, yva = train_test_split(X, y, test_size=0.2, stratify=y, random_state=seed)
    best = max(grid, key=lambda g: roc_auc_score(yva, make(g).fit(Xtr, ytr).predict_proba(Xva)[:, 1]))
    return make(best).fit(X, y), best


def logistic(C):
    return LogisticRegression(C=C, max_iter=2000)


def mlp(alpha, seed=0):
    return MLPClassifier((64, 64), alpha=alpha, learning_rate_init=1e-3, max_iter=500, early_stopping=True,
                         validation_fraction=0.1, n_iter_no_change=20, random_state=seed)


def ocsvm(g):
    return OneClassSVM(kernel="rbf", nu=g[0], gamma=g[1])


def iforest(g):
    return IsolationForest(n_estimators=g[0], max_samples=g[1], random_state=0)


def oneclass(Ftr, Fvi, Fcal, Fte, a, tests):
    X = np.vstack([Ftr, Fvi])
    y = np.r_[np.zeros(len(Ftr)), np.ones(len(Fvi))]
    Xtr, Xva, ytr, yva = train_test_split(X, y, test_size=0.2, stratify=y, random_state=0)
    s0 = StandardScaler().fit(Xtr[ytr == 0])
    sc = StandardScaler().fit(Ftr)
    d = Ftr.shape[1]
    out = {}
    for name, make, grid in (("ocsvm", ocsvm, [(nu, c / d) for nu in (0.01, 0.05, 0.1) for c in (0.01, 0.1, 1, 10)]),
                             ("iforest", iforest, [(t, ms) for t in (100, 300) for ms in (256, 1.0)])):
        ts = time.perf_counter()
        best = max(grid, key=lambda g: roc_auc_score(
            yva, -make(g).fit(s0.transform(Xtr[ytr == 0])).decision_function(s0.transform(Xva))))
        model = make(best).fit(sc.transform(Ftr))
        pr = {"cal": -model.decision_function(sc.transform(Fcal)),
              **{k: -model.decision_function(sc.transform(v)) for k, v in Fte.items()}}
        out[name] = (pr, {"hp": list(best), "time_fit": time.perf_counter() - ts, **second(pr, a, "J", tests)})
    return out


def counts(r, p, shots, T):
    return r.multinomial(shots, p / p.sum(), size=T)


def run(cdir, tau, s1):
    meta, reg, c, circs = M.load(cdir)
    fi = ["qml_linear", "qml", "random_linear", "random"].index(meta["family"])
    key = [fi, meta["n"], meta["L"], meta["circuit"], int(round(tau * 100))]
    st = M.hwm.stat_list(reg)
    n, K = reg.n, hwm.layout(reg)["K"]
    st_all = [(q,) for q in range(n)] + [(a, b) for a in range(n) for b in range(a + 1, n)]
    ca = M.allow(c, tau)
    circ = circs["promise"]
    z = np.load(f"{s1}_probs.npz")
    s1res = json.load(open(f"{s1}.json"))
    names = M.TESTS
    X = {"main": hwm.signs(reg), "all": M.signs_of(n, st_all)}
    Xk = {}
    for k in names:
        if k in M.TARGETS:
            rt, _ = M.target(meta, k)
            lay = meta["targets"][k]["layout"]
            Xk[k] = {"main": M.signs_of(rt.n, M.mapped(st, lay)), "all": M.signs_of(rt.n, M.mapped(st_all, lay))}
        else:
            Xk[k] = X
    t0 = time.perf_counter()
    P, h = grid_probs(circ, reg, ca)
    f, D, Ddiff = fD(P, h, X["main"])
    fa, Da, _ = fD(P, h, X["all"])
    assert np.abs(f - z["f"]).max() < 1e-12 and np.abs(D - z["D"]).max() < 1e-9
    rng = np.random.default_rng([5] + key)
    sv = rng.uniform(0, 1, (N_VIOL_TRAIN, K + n))
    for i in range(N_VIOL_TRAIN):
        bad = rng.choice(K + n, rng.integers(1, 5), replace=False)
        sv[i, bad] = rng.uniform(1.2, 5, len(bad))
    pv = M.probs_batch(circ, reg, ca, sv[:, :K], sv[:, K:])
    t_sim = time.perf_counter() - t0
    res = {"meta": {"cdir": cdir, "tau": tau, "n_stats": len(st), "n_stats_all": len(st_all), "K": K + n,
                    "time_sim": t_sim}, "truth": s1res["truth"], "shots": {}}
    scores = {}
    for N in M.SHOTS:
        cnt = {k: counts(M.test_rng(key, N, k), z[f"p_{k}"], N, 1000 if k == "compliant" else 100) for k in names}
        r = np.random.default_rng([3] + key + [N])
        ccal = counts(r, z["p_compliant"], N, 1000)
        ctr = np.array([counts(r, p, N, 1)[0] for p in z["train"]])
        r2 = np.random.default_rng([6] + key + [N])
        cvi = np.array([counts(r2, p, N, 1)[0] for p in pv])
        m = {v: {k: cnt[k] @ Xk[k][v] / N for k in names} for v in ("main", "all")}
        cal = {v: ccal @ X[v] / N for v in ("main", "all")}
        tr = {v: ctr @ X[v] / N for v in ("main", "all")}
        vi = cvi @ X["main"] / N
        out = {}
        a = M.detect(f, D, N, cal["main"], tr["main"], m["main"])
        out["main"] = M.summary(a, m["main"])
        for k in names:
            assert out["main"][k] == s1res["shots"][str(N)][k], (N, k)
        ap = M.detect(fa, Da, N, cal["all"], tr["all"], m["all"])
        dd = M.detect(f, Ddiff, N, cal["main"], tr["main"], m["main"])
        out["all_pairs"], out["difference_D"] = M.summary(ap, m["all"]), M.summary(dd, m["main"])
        for v, x in (("main", a), ("all_pairs", ap), ("difference_D", dd)):
            scores.update({f"{N}_{v}_{k}": y for k, y in x.items() if k[:2] in ("J_", "M_", "T_")})
        rc = {"cal": range_score(f, D, cal["main"], N), **{k: range_score(f, D, v, N) for k, v in m["main"].items()}}
        out["range_check"] = second(rc, a, "M", m["main"])
        scores.update({f"{N}_range_{k}": y for k, y in rc.items()})
        F = lambda mm: np.array([M.features(f, D, x, N) for x in mm])
        Ftr, Fvi, Fc = F(tr["main"]), F(vi), F(cal["main"])
        Ft = {k: F(v) for k, v in m["main"].items()}
        for name, (pr, o) in oneclass(Ftr, Fvi, Fc, Ft, a, m["main"]).items():
            out[name] = o
            scores.update({f"{N}_{name}_{k}": y for k, y in pr.items()})
        Xtr = np.vstack([Ftr, Fvi])
        y = np.r_[np.zeros(len(Ftr)), np.ones(len(Fvi))]
        sc = StandardScaler().fit(Xtr)
        Fcal = sc.transform(Fc)
        Fte = {k: sc.transform(v) for k, v in Ft.items()}
        for name, make, grid in (("logistic", logistic, (0.01, 0.1, 1, 10)), ("mlp", mlp, (1e-4, 1e-3, 1e-2))):
            ts = time.perf_counter()
            model, hp = fit(make, grid, sc.transform(Xtr), y, 0)
            pr = {"cal": model.predict_proba(Fcal)[:, 1], **{k: model.predict_proba(v)[:, 1] for k, v in Fte.items()}}
            out[name] = {"hp": hp, "time_fit": time.perf_counter() - ts, **second(pr, a, "J", m["main"])}
            scores.update({f"{N}_{name}_{k}": y for k, y in pr.items()})
        res["shots"][N] = out
    return res, scores


def second(s, a, other, tests):
    thr = M.conformal(s["cal"])
    b, thr2 = M.combine(s["cal"], a[f"{other}_cal"])
    return {"thr": float(thr), "thr_JM": float(thr2),
            **{k: {"n": len(tests[k]), "flag": int((s[k] > thr).sum()),
                   "JM": int((np.maximum(s[k] / b[0], a[f"{other}_{k}"] / b[1]) > thr2).sum())} for k in tests}}


if __name__ == "__main__":
    t0 = time.perf_counter()
    res, scores = run(sys.argv[1], float(sys.argv[2]), sys.argv[3])
    res["meta"]["time"] = time.perf_counter() - t0
    np.savez_compressed(f"{sys.argv[4]}.npz", **{k: np.asarray(v, np.float32) for k, v in scores.items()})
    json.dump(res, open(f"{sys.argv[4]}.json", "w"))
    print(json.dumps(res["meta"]), flush=True)
