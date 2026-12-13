"""Approximate f, D and covariance products of one hardware circuit (input of hw_score.py score --cache).
Usage: python src/hw_prep.py <dir> <circuit> <promise index> <cache> [--workers 4] [--threads 2] [--prop_threads 8]
"""
import json
import os
import sys
import time

import main_s5 as S

np, M = S.np, S.M

if __name__ == "__main__":
    d, i, u, cache = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
    import hw_score
    spec = ("hw", d, i, u)
    circ, reg, c = S.load(spec)
    meta = json.load(open(f"{d}/meta.json"))
    out = hw_score.cache_path(cache, meta["n"], meta["L"], i, c)
    if os.path.exists(out):
        sys.exit(0)
    os.makedirs(cache, exist_ok=True)
    S.warm_up_main("approx", M.EPS_F, M.EPS_D)
    mem = S.Mem(tree=True, dt=0.02)
    usr = S.User(circ, reg, c)
    t = {}
    for name, fn, pool in [("f", lambda: usr.f(M.EPS_F), (1, S.PROP_THREADS)),
                           ("D", lambda: usr.D(M.EPS_D), (1, S.PROP_THREADS)),
                           ("cov", lambda: usr.cov(M.EPS_COV), (S.WORKERS, S.THREADS))]:
        usr.pool = S.Pool(spec, *pool)
        t0 = time.perf_counter()
        fn()
        t[name] = time.perf_counter() - t0
        usr.pool.close()
        print(json.dumps({"done": name, "time": t[name]}), flush=True)
    W = sorted(usr.prod)
    np.savez(out + ".tmp.npz", f=usr.fv, D=usr.Dm, W=json.dumps(W),
             prod=np.array([usr.prod[w] for w in W]),
             info=json.dumps({"dir": d, "circuit": i, "promise": u, "time": t, "peak_total_gb": mem.top / 2 ** 30}))
    os.replace(out + ".tmp.npz", out)
    print(json.dumps({"out": out, "time": t, "peak_total_gb": mem.top / 2 ** 30}), flush=True)
