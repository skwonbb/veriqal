"""Exact pipeline on one 8-qubit circuit (Sec. VI-B).
Usage: python src/main_sim.py exact <cdir> <tau> <out prefix>
"""
import json
import os
import sys
import time

import numpy as np
from qiskit import qpy

import hwm
from propagate import fuse, ptms, run, setup
from layout import BASE, scaled
from prep_circuits import devices

SHOTS = (1000, 2000, 5000, 10000, 20000, 50000)
EPS_DEV, EPS_F, EPS_D, EPS_COV = 1e-6, 1e-5, 1e-4, 1e-3
TARGETS = ["A1", "A2", "A3", "B2", "B3"]
TESTS = ["compliant", "A1", "A2", "A3", "B2", "B3", "C3"]


def test_rng(key, N, k):
    return np.random.default_rng([3] + key + [N, TESTS.index(k) + 1])


def load(cdir):
    meta = json.load(open(f"{cdir}/meta.json"))
    reg, c = hwm.load_region(BASE["boston"], meta["n"])
    circs = {}
    for k in meta["targets"]:
        with open(f"{cdir}/{k}.qpy", "rb") as fh:
            circs[k] = qpy.load(fh)[0]
    return meta, reg, c, circs


def subset(rt, ct, qubits):
    loc = {p: i for i, p in enumerate(qubits)}
    used = [rt.qubits.index(p) for p in qubits]
    keep = [k for k, (a, b) in enumerate(rt.edges) if rt.qubits[a] in loc and rt.qubits[b] in loc]
    edges = [(loc[rt.qubits[rt.edges[k][0]]], loc[rt.qubits[rt.edges[k][1]]]) for k in keep]
    dirs = None if rt.directed is None else [(loc[rt.qubits[a]], loc[rt.qubits[b]]) for a, b in rt.directed
                                             if rt.qubits[a] in loc and rt.qubits[b] in loc]
    reg = hwm.Region(qubits, edges, directed=dirs)
    c = dict(ct)
    for k in ("e1", "ex", "ro", "ra", "rb", "T1", "T2", "init", "dsx", "dx"):
        c[k] = np.asarray(ct[k])[used]
    for k in ("e2", "zz", "dcz"):
        c[k] = np.asarray(ct[k])[keep]
    c["qubits"], c["edges"] = reg.qubits, reg.edges
    return reg, c


def target(meta, k):
    n, t = meta["n"], meta["targets"][k]
    if k == "B1":
        rt, ct = hwm.load_region(BASE["boston"], n, qubits=t["qubits"])
    else:
        rt, ct = devices(n)[k]
        if k.startswith("A"):
            rt, ct = subset(rt, ct, t["qubits"])
    assert [int(p) for p in rt.qubits] == t["qubits"] and [list(e) for e in rt.edges] == t["edges"], k
    return rt, ct


def allow(c, tau):
    a = dict(c)
    for k in ("e1", "ex", "e2", "ro", "init", "zz"):
        a[k] = np.asarray(c[k]) * (1 + tau)
    a["T1"], a["T2"] = np.asarray(c["T1"]) / (1 + tau), np.asarray(c["T2"]) / (1 + tau)
    return a


def mapped(st, fl):
    return [tuple(sorted(fl[q] for q in s)) for s in st]


def raw_pauli(circ, reg, c, stats, eps, verbose=False):
    els, cache = setup(reg, c, circ)
    jl = hwm._jl()
    out = []
    for s in stats:
        o = fuse(ptms(els, hwm.light_cone(els, s), cache), True)
        v, m, t = run(jl, o, reg.n, s, eps)
        out.append(v)
        if verbose:
            print(f"  {s}: terms {m} {t:.1f}s", flush=True)
    return np.array(out)


def _jl_sum():
    jl = hwm._jl()
    if not hasattr(_jl_sum, "ready"):
        jl.seval("""
        function _hw_expect_sum(maps, nq, sets, coeffs, eps)
            psum = PauliSum(nq)
            for (qs, cf) in zip(sets, coeffs)
                add!(psum, isempty(qs) ? PauliString(nq, :I, 1, cf) : PauliString(nq, fill(:Z, length(qs)), collect(Int, qs), cf))
            end
            _hw_run2!(maps, psum.terms, Float64(eps))
            return (overlapwithzero(psum), length(psum.terms))
        end
        """)
        _jl_sum.ready = True
    return jl


def measured_products(circ, reg, c, W, eps):
    import itertools
    els, cache = setup(reg, c, circ)
    jl = _jl_sum()
    e = np.minimum(0.5, c["ro"])
    al, be = 1 - (c["ra"] + c["rb"]) * e, (c["rb"] - c["ra"]) * e
    out = []
    for w in W:
        o = fuse(ptms(els, hwm.light_cone(els, w), cache), True)
        qinds = [[q + 1 for q in qs] for qs, _ in o]
        rows = [[[(int(j), float(R[a, j])) for j in np.nonzero(R[a])[0]] for a in range(R.shape[0])] for _, R in o]
        maps = jl._hw_build_f2(qinds, rows, reg.n)
        sets, cf = [], []
        for z in itertools.product((0, 1), repeat=len(w)):
            sets.append([q + 1 for q, b in zip(w, z) if b])
            cf.append(float(np.prod([al[q] if b else be[q] for q, b in zip(w, z)])))
        out.append(jl._hw_expect_sum(maps, reg.n, sets, cf, eps)[0])
    return np.array(out)


def products(reg, circ, c):
    els = hwm.elements(circ, reg, c)
    st = hwm.stat_list(reg)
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


def shot_cov(st, mu, prod):
    idx = {s: i for i, s in enumerate(st)}
    S = np.diag(1 - mu ** 2)
    for a in range(len(st)):
        for b in range(a + 1, len(st)):
            w = tuple(sorted(set(st[a]) ^ set(st[b])))
            if not w:
                continue
            if w in idx:
                v = mu[idx[w]]
            elif w in prod:
                v = prod[w]
            else:
                continue
            S[a, b] = S[b, a] = v - mu[a] * mu[b]
    w, V = np.linalg.eigh(S)
    return (V * np.clip(w, 1e-9, None)) @ V.T


def measured_fD(raw, graw, reg, c):
    st = hwm.stat_list(reg)
    K = graw.shape[1]
    f = hwm.readout_apply(raw, reg, c)
    single = {s[0]: i for i, s in enumerate(st) if len(s) == 1}
    e = np.minimum(0.5, c["ro"])
    a_, b_ = c["ra"] * e, c["rb"] * e
    al, be = 1 - a_ - b_, b_ - a_
    D = np.zeros((K + reg.n, len(st)))
    for i, s in enumerate(st):
        if len(s) == 1:
            D[:K, i] = -al[s[0]] * graw[i]
        else:
            u, v = s
            D[:K, i] = -(al[u] * al[v] * graw[i] + al[u] * be[v] * graw[single[u]] + be[u] * al[v] * graw[single[v]])
    for q in range(reg.n):
        rp, rm = np.ones(reg.n), np.ones(reg.n)
        rp[q], rm[q] = 1 + 1e-5, 1 - 1e-5
        D[K + q] = -(hwm.readout_apply(raw, reg, c, rp) - hwm.readout_apply(raw, reg, c, rm)) / 2e-5
    return f, D


def items_over(meta, k, c, tau, ct):
    t, p = meta["targets"][k], meta["targets"]["promise"]
    if t["n2q"] > p["n2q"]:
        return ["recompiled"]
    fl, ca = t["layout"], allow(c, tau)
    eidx = {tuple(e): i for i, e in enumerate(t["edges"])}
    over = []
    for q in range(meta["n"]):
        for key in ("e1", "ex", "ro", "init"):
            if ct[key][fl[q]] > ca[key][q] * (1 + 1e-9):
                over.append(f"{key}_{q}")
        for key in ("T1", "T2"):
            if ct[key][fl[q]] < ca[key][q] * (1 - 1e-9):
                over.append(f"{key}_{q}")
    for i, (a, b) in enumerate(p["edges"]):
        j = eidx.get(tuple(sorted((fl[a], fl[b]))))
        if j is None:
            over.append(f"edge_{i}")
            continue
        if ct["e2"][j] > ca["e2"][i] * (1 + 1e-9):
            over.append(f"e2_{i}")
        if abs(ct["zz"][j]) > abs(ca["zz"][i]) * (1 + 1e-9):
            over.append(f"zz_{i}")
    return over


def _bvls(A, b, ub):
    from scipy.optimize import lsq_linear
    try:
        return lsq_linear(A, b, bounds=(0, ub), method="bvls")
    except np.linalg.LinAlgError:
        return lsq_linear(A, b, bounds=(0, ub), method="trf", lsq_solver="lsmr", tol=1e-10, max_iter=2000)


def features(f, D, m, shots):
    sig = np.sqrt(np.clip(1 - m ** 2, 1e-4, None) / shots)
    z = (m - f) / sig
    A = D.T / sig[:, None]
    b = (f + D.sum(0) - m) / sig
    rc = _bvls(A, b, 1)
    ru = _bvls(A, b, 20)
    Dn = -D / sig[None, :]
    ev = (Dn @ z) / np.clip(np.linalg.norm(Dn, axis=1), 1e-12, None)
    return np.concatenate([z, A @ rc.x - b, ev, [2 * rc.cost, 2 * rc.cost - 2 * ru.cost]])


def conformal(cal, alpha=0.05):
    s = np.sort(cal)
    k = int(np.ceil((len(s) + 1) * (1 - alpha)))
    return s[min(k, len(s)) - 1]


def combine(cal_j, cal_m, alpha=0.05):
    h = len(cal_j) // 2
    b = (max(np.quantile(cal_j[:h], 0.95), 1e-12), max(np.quantile(cal_m[:h], 0.95), 1e-12))
    return b, conformal(np.maximum(cal_j[h:] / b[0], cal_m[h:] / b[1]), alpha)


def detect(f, D, shots, m_cal, m_train, tests):
    from sklearn.covariance import LedoitWolf
    from sklearn.preprocessing import StandardScaler
    Fc = np.array([features(f, D, m, shots) for m in m_cal])
    Ft = np.array([features(f, D, m, shots) for m in m_train])
    Fe = {k: np.array([features(f, D, m, shots) for m in v]) for k, v in tests.items()}
    sc = StandardScaler().fit(Ft)
    lw = LedoitWolf().fit(sc.transform(Ft))
    maha = lambda F: lw.mahalanobis(sc.transform(F))
    out = {"J_cal": Fc[:, -2], "M_cal": maha(Fc)}
    out["thr_J"], out["thr_M"] = conformal(out["J_cal"]), conformal(out["M_cal"])
    out["b_JM"], out["thr_JM"] = combine(out["J_cal"], out["M_cal"])
    for k, F in Fe.items():
        out[f"J_{k}"], out[f"M_{k}"] = F[:, -2], maha(F)
        out[f"T_{k}"] = np.maximum(out[f"J_{k}"] / out["b_JM"][0], out[f"M_{k}"] / out["b_JM"][1])
    return out


def signs_of(n, stats):
    idx = np.arange(2 ** n)
    zs = 1 - 2 * ((idx[:, None] >> np.arange(n)[None, :]) & 1)
    return np.stack([np.prod(zs[:, list(s)], axis=1) for s in stats], 1)


def sample(rng, p, X, shots, T):
    return rng.multinomial(shots, p / p.sum(), size=T) @ X / shots


def probs_batch(circ, reg, c, S, R, batch=250):
    import ptm_sim
    return np.concatenate([ptm_sim.probs(circ, reg, c, S[i:i + batch], R[i:i + batch]) for i in range(0, len(S), batch)])


def exact_fD(circ, reg, c, h=1e-3):
    K, n = hwm.layout(reg)["K"], reg.n
    X = hwm.signs(reg)
    S = np.ones((1 + 2 * (K + n), K + n))
    for k in range(K + n):
        S[1 + 2 * k, k], S[2 + 2 * k, k] = 1 + h, 1 - h
    v = probs_batch(circ, reg, c, S[:, :K], S[:, K:]) @ X
    return v[0], -(v[1::2] - v[2::2]) / (2 * h)


def run_exact(cdir, tau, n_comp=1000, n_viol=100, n_cal=1000, n_train=1000, keep=None, probs=None):
    meta, reg, c, circs = load(cdir)
    fi = ["qml_linear", "qml", "random_linear", "random"].index(meta["family"])
    key = [fi, meta["n"], meta["L"], meta["circuit"], int(round(tau * 100))]
    st = hwm.stat_list(reg)
    K, n = hwm.layout(reg)["K"], reg.n
    ca = allow(c, tau)
    circ = circs["promise"]
    X = hwm.signs(reg)
    Xs = {"compliant": X, "C3": X}
    truth = {"C3": ["C3"]}
    for k in TARGETS:
        rt, ct = target(meta, k)
        Xs[k] = signs_of(rt.n, mapped(st, meta["targets"][k]["layout"]))
        truth[k] = items_over(meta, k, c, tau, ct)
    rng = np.random.default_rng([2] + key)
    s_tr = rng.uniform(0, 1, (n_train, K + n))
    if probs is not None:
        z = np.load(probs)
        assert np.array_equal(z["s_train"], s_tr)
        f, D, train = z["f"], z["D"], z["train"]
        pd = {k: z[f"p_{k}"] for k in TESTS}
    else:
        f, D = exact_fD(circ, reg, ca)
        one = lambda r: (np.ones((1, hwm.layout(r)["K"])), np.ones((1, r.n)))
        p = lambda cc, rr, cal: probs_batch(cc, rr, cal, *one(rr))[0]
        pd = {"compliant": p(circ, reg, ca), "C3": p(circ, reg, scaled(ca, "c3", None))}
        for k in TARGETS:
            rt, ct = target(meta, k)
            pd[k] = p(circs[k], rt, ct)
        train = probs_batch(circ, reg, ca, s_tr[:, :K], s_tr[:, K:])
    dist = {k: (pd[k], Xs[k]) for k in TESTS}
    if keep is not None:
        keep.update({"f": f, "D": D, "train": train, "s_train": s_tr, **{f"p_{k}": v for k, v in pd.items()}})
    res = {"meta": {"cdir": cdir, "tau": tau, "n_stats": len(st), "K": K + n}, "truth": truth, "shots": {}}
    scores = {}
    for N in SHOTS:
        tests = {k: sample(test_rng(key, N, k), pk, Xk, N, n_comp if k == "compliant" else n_viol)
                 for k, (pk, Xk) in dist.items()}
        r = np.random.default_rng([3] + key + [N])
        m_cal = sample(r, dist["compliant"][0], X, N, n_cal)
        m_tr = np.array([sample(r, pk, X, N, 1)[0] for pk in train])
        a = detect(f, D, N, m_cal, m_tr, tests)
        res["shots"][N] = summary(a, tests)
        scores.update({f"{N}_{k}": v.astype(np.float32) for k, v in a.items() if k[:2] in ("J_", "M_", "T_")})
    return res, scores


def summary(a, tests):
    out = {"thr_J": float(a["thr_J"]), "thr_M": float(a["thr_M"]), "thr_JM": float(a["thr_JM"]),
           "b_JM": [float(x) for x in a["b_JM"]]}
    for k in tests:
        out[k] = {"n": len(tests[k]), "J": int((a[f"J_{k}"] > a["thr_J"]).sum()), "M": int((a[f"M_{k}"] > a["thr_M"]).sum()),
                  "JM": int((a[f"T_{k}"] > a["thr_JM"]).sum())}
    return out


def save(out, res, scores):
    import os
    os.makedirs(os.path.dirname(out), exist_ok=True)
    np.savez_compressed(f"{out}.npz", **scores)
    json.dump(res, open(f"{out}.json", "w"))


if __name__ == "__main__":
    if sys.argv[1] == "exact":
        t0 = time.perf_counter()
        keep, pf = {}, f"{sys.argv[4]}_probs.npz"
        res, scores = run_exact(sys.argv[2], float(sys.argv[3]), keep=keep, probs=pf if os.path.exists(pf) else None)
        res["meta"]["time"] = time.perf_counter() - t0
        save(sys.argv[4], res, scores)
        if not os.path.exists(pf):
            np.savez_compressed(pf, **keep)
        print(json.dumps(res["meta"]), flush=True)
