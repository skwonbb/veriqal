"""Compliant runs better than the published calibration, exact detector (Sec. VI-B).
Usage: python src/main_better.py <cdir> <tau> <exact prefix> <out prefix>
"""
import json
import sys
import time

import numpy as np

import hwm
import main_sim as M

CASES = ["half", "rand", "edge"]
N_RUN = 1000


def settings(rng, case, K):
    if case == "half":
        return np.full((1, K), 0.5)
    if case == "rand":
        return rng.uniform(0, 1, (N_RUN, K))
    return rng.integers(0, 2, (N_RUN, K)).astype(float)


def main(cdir, tau, s1, out):
    t0 = time.perf_counter()
    meta, reg, c, circs = M.load(cdir)
    fi = ["qml_linear", "qml", "random_linear", "random"].index(meta["family"])
    key = [fi, meta["n"], meta["L"], meta["circuit"], int(round(tau * 100))]
    K, n = hwm.layout(reg)["K"], reg.n
    ca = M.allow(c, tau)
    circ = circs["promise"]
    X = hwm.signs(reg)
    z = np.load(f"{s1}_probs.npz")
    f, D, train, p0 = z["f"], z["D"], z["train"], z["p_compliant"]
    ref = json.load(open(f"{s1}.json"))
    dist = {}
    for i, case in enumerate(CASES):
        S = settings(np.random.default_rng([5] + key + [i]), case, K + n)
        dist[case] = M.probs_batch(circ, reg, ca, S[:, :K], S[:, K:])
    res = {"meta": {"cdir": cdir, "tau": tau}, "shots": {}}
    scores = {}
    for N in M.SHOTS:
        r = np.random.default_rng([3] + key + [N])
        m_cal = M.sample(r, p0, X, N, 1000)
        m_tr = np.array([M.sample(r, pk, X, N, 1)[0] for pk in train])
        tests = {}
        for i, case in enumerate(CASES):
            rt = np.random.default_rng([6] + key + [N, i])
            P = dist[case]
            tests[case] = (M.sample(rt, P[0], X, N, N_RUN) if len(P) == 1
                           else np.array([M.sample(rt, p, X, N, 1)[0] for p in P]))
        a = M.detect(f, D, N, m_cal, m_tr, tests)
        assert np.isclose(a["thr_JM"], ref["shots"][str(N)]["thr_JM"]), (N, a["thr_JM"])
        res["shots"][N] = M.summary(a, tests)
        scores.update({f"{N}_{k}": v.astype(np.float32) for k, v in a.items() if k[:2] in ("J_", "M_", "T_")})
    res["meta"]["time"] = time.perf_counter() - t0
    M.save(out, res, scores)
    print(json.dumps(res["meta"]), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], float(sys.argv[2]), sys.argv[3], sys.argv[4])
