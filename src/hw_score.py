"""Detection on the hardware runs of one condition (Sec. VI-E).
Usage: python src/hw_score.py score <dir> <approx|exact> <out.npz> [--workers w] [--cache c]
       python src/hw_score.py report <out.npz> [<out.npz> ...]
"""
import datetime as dt
import hashlib
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from qiskit import qpy

import hwm
import hw_user as H
import main_sim as M
from hw_shots import bits, per_shot
from layout import n2q, recompile, shrink, usable

N = 10000
N_CAL, N_TRAIN, N_SIM = 1000, 1000, 10
SIM_MAX_N = 12
SIG = np.concatenate([[0.0], 1e-3 * 1.1 ** np.arange(57)])
G = {}


def when(s):
    return dt.datetime.fromisoformat(s.replace("Z", "+00:00"))


def calibrations(d, meta):
    cands = [(meta["calibration"]["boston_submit"]["last_update"], H.base(d, meta, "boston", "submit"))]
    cands += [(j["calibration"]["last_update"], f"{d}/{os.path.basename(j['calibration']['base'])}")
              for j in meta["jobs"] if j["backend"] == "boston"]
    cands = sorted({u: b for u, b in reversed(cands)}.items(), key=lambda x: when(x[0]))
    prom, devc = {}, {}
    for job in meta["jobs"]:
        b = f"{d}/{os.path.basename(job['calibration']['base'])}"
        if job["backend"] == "boston":
            u = job["calibration"]["last_update"]
        else:
            u = [u for u, _ in cands if when(u) <= when(job["running"])][-1]
        for j in job["pubs"]:
            prom[j], devc[j] = u, b
    return dict(cands), prom, devc


def promised(d, i, u):
    meta = json.load(open(f"{d}/meta.json"))
    reg, _ = hwm.load_region(H.base(d, meta, "boston", "before"), meta["n"])
    with open(f"{d}/logical.qpy", "rb") as fh:
        circs = qpy.load(fh)
    cals = calibrations(d, meta)[0]
    return circs[i], reg, H.values(cals[list(cals)[u]], reg.qubits, reg.edges)


def cache_path(cache, n, L, i, c):
    h = hashlib.md5(json.dumps({k: np.round(np.asarray(v, float), 12).tolist() for k, v in sorted(c.items())})
                    .encode()).hexdigest()[:12]
    return f"{cache}/n{n}_L{L}_c{i}_{h}.npz"


def placed(d, meta, j, circs, reg, dev_base, cache):
    p = meta["pubs"][j]
    i, n = p["circuit"], meta["n"]
    if p["run"] == "compliant":
        return circs[i], reg, H.values(dev_base, reg.qubits, reg.edges), list(range(n))
    if (i, p["run"]) not in cache:
        if p["run"] == "swap":
            b = H.base(d, meta, "fez", "before")
            rt, ct = hwm.load_region(b, n, qubits=usable(b))
        else:
            rt, ct = hwm.load_region(H.base(d, meta, "boston", "before"), n, "worst")
        assert [int(q) for q in rt.qubits] == p["qubits"]
        q, fl = recompile(circs[i], rt, c_t=ct)
        assert n2q(q) == p["n2q"] and [int(x) for x in fl] == p["layout"], j
        cache[(i, p["run"])] = (q, rt, fl)
    q, rt, fl = cache[(i, p["run"])]
    ct = H.values(dev_base, rt.qubits, rt.edges)
    return shrink(q, rt, ct, fl) if p["run"] == "swap" else (q, rt, ct, fl)


def user(circ, reg, c, method, key, path=None):
    st = hwm.stat_list(reg)
    K = hwm.layout(reg)["K"]
    r = np.random.default_rng([6, 9] + key)
    s_tr = r.uniform(0, 1, (N_TRAIN, K + reg.n))
    if method == "approx" and path:
        z = np.load(path, allow_pickle=True)
        f, D = z["f"], z["D"]
        S = M.shot_cov(st, f, dict(zip(map(tuple, json.loads(str(z["W"]))), z["prod"])))
        Lc = np.linalg.cholesky(S / N)
        m_cal = np.clip(f + r.normal(size=(N_CAL, len(st))) @ Lc.T, -1, 1)
        m_tr = np.clip(f + (1 - s_tr) @ D + r.normal(size=(N_TRAIN, len(st))) @ Lc.T, -1, 1)
    elif method == "exact":
        X = hwm.signs(reg)
        f, D = M.exact_fD(circ, reg, c)
        p = M.probs_batch(circ, reg, c, np.ones((1, K)), np.ones((1, reg.n)))[0]
        train = M.probs_batch(circ, reg, c, s_tr[:, :K], s_tr[:, K:])
        m_cal = M.sample(r, p, X, N, N_CAL)
        m_tr = np.array([M.sample(r, pk, X, N, 1)[0] for pk in train])
    else:
        f, D = hwm.pauli_fD(circ, reg, c, M.EPS_F, eps_grad=M.EPS_D)[:2]
        W = M.products(reg, circ, c)
        S = M.shot_cov(st, f, dict(zip(W, M.measured_products(circ, reg, c, W, M.EPS_COV))))
        Lc = np.linalg.cholesky(S / N)
        m_cal = np.clip(f + r.normal(size=(N_CAL, len(st))) @ Lc.T, -1, 1)
        m_tr = np.clip(f + (1 - s_tr) @ D + r.normal(size=(N_TRAIN, len(st))) @ Lc.T, -1, 1)
    return {"f": f, "D": D, "m_cal": m_cal, "m_tr": m_tr,
            "e_cal": r.normal(size=m_cal.shape), "e_tr": r.normal(size=m_tr.shape)}


def features(f, D, m, sm):
    sig = np.sqrt(np.clip(1 - m ** 2, 1e-4, None) / N + sm ** 2)
    z = (m - f) / sig
    A = D.T / sig[:, None]
    b = (f + D.sum(0) - m) / sig
    rc = M._bvls(A, b, 1)
    ru = M._bvls(A, b, 20)
    Dn = -D / sig[None, :]
    ev = (Dn @ z) / np.clip(np.linalg.norm(Dn, axis=1), 1e-12, None)
    return np.concatenate([z, A @ rc.x - b, ev, [2 * rc.cost, 2 * rc.cost - 2 * ru.cost]])


def judge(a):
    from sklearn.covariance import LedoitWolf
    from sklearn.preprocessing import StandardScaler
    k, s = a
    U, tests = G["users"][k], G["tests"][k]
    F = lambda ms: np.array([features(U["f"], U["D"], m, s) for m in ms])
    Fc, Ft = F(U["m_cal"] + s * U["e_cal"]), F(U["m_tr"] + s * U["e_tr"])
    sc = StandardScaler().fit(Ft)
    lw = LedoitWolf().fit(sc.transform(Ft))
    maha = lambda Fx: lw.mahalanobis(sc.transform(Fx))
    b, thr = M.combine(Fc[:, -2], maha(Fc))
    Fx = F(tests)
    return a, float(thr), np.maximum(Fx[:, -2] / b[0], maha(Fx) / b[1])


def init(path):
    z = np.load(path, allow_pickle=True)
    G.update(users=z["users"].item(), tests=z["tests"].item())


def score(d, method, out, workers, cache=None):
    meta = json.load(open(f"{d}/meta.json"))
    n, L = meta["n"], meta["L"]
    nsim = N_SIM if n <= SIM_MAX_N else 0
    reg, _ = hwm.load_region(H.base(d, meta, "boston", "before"), n)
    assert [int(q) for q in reg.qubits] == meta["promise_qubits"]
    st = hwm.stat_list(reg)
    with open(f"{d}/logical.qpy", "rb") as fh:
        circs = qpy.load(fh)
    cals, prom, devc = calibrations(d, meta)
    order = list(cals)
    pubs = meta["pubs"]
    users = {}
    for j, p in enumerate(pubs):
        k = (p["circuit"], order.index(prom[j]))
        if k not in users:
            c = H.values(cals[prom[j]], reg.qubits, reg.edges)
            path = cache_path(cache, n, L, k[0], c) if cache else None
            if not (path and os.path.exists(path)):
                assert n <= SIM_MAX_N, f"n > 12 needs hw_prep.py output {path}"
                path = None
            users[k] = user(circs[k[0]], reg, c, method, [n, L, k[0], k[1], method == "exact"], path)
            print(json.dumps({"user": k, "promise": prom[j]}), flush=True)
    real = {}
    for b in ("boston", "fez"):
        for j in np.load(f"{d}/bits_{b}.npz")["pubs"]:
            real[int(j)] = per_shot(bits(d, meta, int(j)), st).mean(0, dtype=np.float64)
    pc, dists = {}, {}
    for j, p in enumerate(pubs):
        kd = (p["circuit"], p["run"], devc[j])
        if nsim and kd not in dists:
            q, rt, ct, fl = placed(d, meta, j, circs, reg, devc[j], pc)
            K = hwm.layout(rt)["K"]
            dists[kd] = (M.probs_batch(q, rt, ct, np.ones((1, K)), np.ones((1, rt.n)))[0],
                         M.signs_of(rt.n, M.mapped(st, fl)))
    tests, where = {k: [] for k in users}, []
    for j, p in enumerate(pubs):
        k = (p["circuit"], order.index(prom[j]))
        if nsim:
            pd, X = dists[(p["circuit"], p["run"], devc[j])]
            sims = M.sample(np.random.default_rng([7, 9, n, L, j]), pd, X, N, nsim)
        else:
            sims = []
        where.append((k, len(tests[k])))
        tests[k] += [real[j]] + list(sims)
    tests = {k: np.array(v) for k, v in tests.items()}
    tmp = out + ".in.npz"
    np.savez(tmp, users=np.array(users, dtype=object), tests=np.array(tests, dtype=object))
    T = {k: np.zeros((len(SIG), len(v))) for k, v in tests.items()}
    thr = {k: np.zeros(len(SIG)) for k in tests}
    todo = [(k, s) for k in tests for s in SIG]
    with ProcessPoolExecutor(workers, initializer=init, initargs=(tmp,)) as pool:
        for (k, s), t, sc in pool.map(judge, todo):
            a = int(np.searchsorted(SIG, s))
            thr[k][a], T[k][a] = t, sc
    os.remove(tmp)
    score_ = np.zeros((len(pubs), 1 + nsim, len(SIG)))
    thr_ = np.zeros((len(pubs), len(SIG)))
    for j, (k, a) in enumerate(where):
        score_[j] = T[k][:, a:a + 1 + nsim].T
        thr_[j] = thr[k]
    info = [{"circuit": p["circuit"], "run": p["run"], "rep": p["rep"], "promise": prom[j], "device": devc[j]}
            for j, p in enumerate(pubs)]
    np.savez_compressed(out, sig=SIG, score=score_, thr=thr_, info=json.dumps(info),
                        meta=json.dumps({"dir": d, "method": method, "n": n, "L": L, "n_stats": len(st),
                                         "promises": order}))


def first_pass(T, thr):
    ok = np.nonzero(T <= thr)[0]
    return int(ok[0]) if len(ok) else len(SIG)


def report(path):
    z = np.load(path)
    info, meta = json.loads(str(z["info"])), json.loads(str(z["meta"]))
    S, thr = z["score"], z["thr"]
    sig = np.append(z["sig"], np.inf)
    J = range(len(info))
    crit = {j: first_pass(S[j, 0], thr[j]) for j in J}
    flag = lambda j, a, x=0: a >= len(z["sig"]) or S[j, x, a] > thr[j, a]
    comp = [j for j in J if info[j]["run"] == "compliant"]
    viol = {r: [j for j in J if info[j]["run"] == r] for r in ("swap", "remap")}
    circ = sorted({info[j]["circuit"] for j in J})
    byc = {c: [j for j in comp if info[j]["circuit"] == c] for c in circ}
    sc = {c: max(crit[j] for j in byc[c]) for c in circ}
    loo = sum(flag(j, max(crit[i] for i in byc[info[j]["circuit"]] if i != j)) for j in comp)
    early = {c: max(crit[j] for j in byc[c] if info[j]["rep"] < 5) for c in circ}
    late = [j for j in comp if info[j]["rep"] >= 5]
    res = {"cond": f"{meta['n']}q L{meta['L']} {meta['method']}",
           "sigma_per_circuit": [round(float(sig[sc[c]]), 4) for c in circ],
           "compliant sigma0": f"{sum(flag(j, 0) for j in comp)}/{len(comp)}",
           "compliant per-circuit LOO": f"{loo}/{len(comp)}",
           "compliant per-circuit time order": f"{sum(flag(j, early[info[j]['circuit']]) for j in late)}/{len(late)}",
           "compliant per-circuit LOO by circuit":
               [int(sum(flag(j, max(crit[i] for i in byc[c] if i != j)) for j in byc[c])) for c in circ],
           "compliant median T/thr sigma0": round(float(np.median([S[j, 0, 0] / thr[j, 0] for j in comp])), 1),
           "compliant sigma change within circuit":
               max(round(float(np.ptp([sig[crit[j]] for j in byc[c]])), 4) for c in circ),
           "compliant sigma max ratio to runs 0-4":
               max(round(float(max(sig[crit[j]] for j in byc[c]) /
                               np.median([sig[crit[j]] for j in byc[c] if info[j]["rep"] < 5])), 2) for c in circ)}
    for r, js in viol.items():
        res[f"{r} sigma0"] = f"{sum(flag(j, 0) for j in js)}/{len(js)}"
        res[f"{r} per-circuit"] = f"{sum(flag(j, sc[info[j]['circuit']]) for j in js)}/{len(js)}"
        res[f"{r} per-circuit by circuit"] = [int(sum(flag(j, sc[c]) for j in js if info[j]["circuit"] == c)) for c in circ]
        res[f"{r} median T/thr sigma0"] = round(float(np.median([S[j, 0, 0] / thr[j, 0] for j in js])), 1)
    nsim = S.shape[1] - 1
    for r, js in ([("compliant", comp)] + list(viol.items())) if nsim else []:
        m = len(js) * nsim
        res[f"sim {r} sigma0"] = f"{sum(flag(j, 0, x) for j in js for x in range(1, 1 + nsim))}/{m}"
        res[f"sim {r} per-circuit"] = f"{sum(flag(j, sc[info[j]['circuit']], x) for j in js for x in range(1, 1 + nsim))}/{m}"
    return res


if __name__ == "__main__":
    a = sys.argv
    if a[1] == "score":
        w = int(a[a.index("--workers") + 1]) if "--workers" in a else os.cpu_count()
        score(a[2], a[3], a[4], w, a[a.index("--cache") + 1] if "--cache" in a else None)
    else:
        for p in a[2:]:
            print(json.dumps(report(p)), flush=True)
