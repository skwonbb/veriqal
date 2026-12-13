"""User cost per step on one circuit (Sec. VI-G).
Usage: python src/main_s5.py <n> <L> <c> <exact|approx> <out.json> [--steps f,D,cov] [--eps_f e] [--eps_d e] [--eps_cov e]
       [--workers 4] [--threads 2] [--prop_threads 8]
"""
import ctypes
import json
import multiprocessing as mp
import os
import sys
import threading
import time
from multiprocessing.connection import wait


def opt(name, default):
    return type(default)(sys.argv[sys.argv.index(name) + 1]) if name in sys.argv else default


THREADS = int(os.environ.get("VERIQAL_THREADS", 0)) or opt("--threads", 8)
WORKERS = opt("--workers", 1)
PROP_THREADS = opt("--prop_threads", 8)
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["PYTHON_JULIACALL_THREADS"] = str(THREADS)
os.environ["PYTHON_JULIACALL_HANDLE_SIGNALS"] = "yes"
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[v] = str(THREADS)

import numpy as np
import psutil

import hwm
import main_sim as M
import select_regions as SR
from layout import BASE
from prep_circuits import FAM

hwm.SIM.set_options(max_parallel_threads=THREADS)
N_CAL, N_TRAIN, SHOTS = 1000, 1000, 10000


def load(spec):
    if spec[0] == "hw":
        import hw_score
        return hw_score.promised(*spec[1:])
    return circuit(*spec)


def circuit(n, L, ci):
    if n in (8, 50, 100):
        meta, reg, c, circs = M.load(f"data/circuits/n{n}/qml_L{L}_c{ci}")
        return circs["promise"], reg, M.allow(c, 0.0)
    qrows, erows = SR.load_csv(BASE["boston"])
    q, cz, nb = SR.graph(qrows, erows)
    cands = SR.paths(nb, n) if n <= 14 else SR.grown(nb, cz, n)
    best = min(cands, key=lambda r: SR.score(r, q, cz))
    reg, c = hwm.load_region(BASE["boston"], n, qubits=best)
    return hwm.logical_circuit(reg, L, [0, FAM.index("qml"), n, L, ci], "qml"), reg, M.allow(c, 0.0)


class Mem:

    def __init__(self, tree=False, dt=0.005):
        self.p, self.tree, self.dt = psutil.Process(), tree, dt
        self.top = self.cur = self.rss()
        threading.Thread(target=self.watch, daemon=True).start()

    def rss(self):
        ps = [self.p] + (self.p.children(True) if self.tree else [])
        s = 0
        for p in ps:
            try:
                s += p.memory_info().rss
            except psutil.Error:
                pass
        return s

    def watch(self):
        while True:
            r = self.rss()
            self.top, self.cur = max(self.top, r), max(self.cur, r)
            time.sleep(self.dt)

    def reset(self):
        self.cur = self.rss()

    def peak(self):
        return self.cur / 2 ** 30


def jl_sum_mt():
    jl = hwm._jl()
    if not hasattr(jl_sum_mt, "ready"):
        jl.seval("""
        function _hw_expect_summt(maps, nq, sets, coeffs, eps)
            S = Threads.nthreads()
            TT = PauliPropagation.getinttype(nq)
            ds = [Dict{TT,Float64}() for _ in 1:S]
            for (qs, cf) in zip(sets, coeffs)
                p = isempty(qs) ? PauliString(nq, :I, 1, 1.0).term : PauliString(nq, fill(:Z, length(qs)), collect(Int, qs), 1.0).term
                d = ds[_hw_sh(p, S)]
                d[p] = get(d, p, 0.0) + cf
            end
            _hw_run2mt!(maps, ds, Float64(eps))
            return sum(overlapwithzero(PauliSum(nq, d)) for d in ds)
        end
        """)
        jl_sum_mt.ready = True
    return jl


def jl_lowmem():
    jl = hwm._jl()
    if not hasattr(jl_lowmem, "ready"):
        jl.seval("""
        const _s5_base = Ref(0.0)
        const _s5_wt = Ref(0.0)
        _s5_get(ann::UInt, i::Int) = unsafe_load(Ptr{Float64}(ann), i)
        _s5_set(ann::UInt, i::Int, x) = ann == 0 || unsafe_store!(Ptr{Float64}(ann), Float64(x), i)
        _s5_init() = (GC.gc(); _s5_base[] = Float64(Base.gc_live_bytes()))
        _s5_live() = max(Float64(Base.gc_live_bytes()) - _s5_base[], 0.0)
        function _s5_free(ann::UInt, W::Int, me::Int, reserve::Float64)
            ann == 0 && return Float64(Sys.free_memory()) - reserve
            s = _s5_get(ann, 3W + 1) - reserve - _s5_live()
            for i in 1:W
                i == me || (s -= _s5_get(ann, i))
            end
            return s
        end
        function _s5_room(ann::UInt, W::Int, me::Int, reserve::Float64)
            free = _s5_free(ann, W, me, reserve)
            (free > 0 || ann == 0) && return free
            GC.gc(false)
            free = _s5_free(ann, W, me, reserve)
            free > 0 && return free
            GC.gc(true)
            free = _s5_free(ann, W, me, reserve)
            free > 0 && return free
            t0 = time()
            _s5_set(ann, 2W + me, 1.0)
            while true
                _s5_set(ann, me, _s5_live())
                Libc.systemsleep(0.05)
                free = _s5_free(ann, W, me, reserve)
                free > 0 && break
                alone = all(i == me || _s5_get(ann, W + i) == 0 || _s5_get(ann, 2W + i) == 1 for i in 1:W)
                alone && all(_s5_get(ann, 2W + i) == 0 for i in 1:me-1) && break
            end
            _s5_set(ann, 2W + me, 0.0)
            _s5_wt[] += time() - t0
            return free
        end
        function _s5_run!(maps::Vector{_HWMap{TT,CT}}, ds::Vector{Dict{TT,CT}}, eps::Float64, reserve::Float64,
                          ann::UInt, W::Int, me::Int) where {TT,CT}
            _s5_wt[] = 0.0
            _s5_set(ann, W + me, 1.0)
            S = length(ds)
            inc = [Dict{TT,CT}() for _ in 1:S]
            lk = [ReentrantLock() for _ in 1:S]
            bufs = [[Dict{TT,CT}() for _ in 1:S] for _ in 1:S]
            smalls = [TT[] for _ in 1:S]
            e = 2.0 * (sizeof(TT) + sizeof(CT))
            rho, Rmax = 4.0, 1
            for g in Iterators.reverse(maps)
                nd = sum(length, ds)
                need = rho * nd * e
                free = _s5_room(ann, W, me, reserve)
                R = need <= free ? 1 : (free <= 0 ? 256 : clamp(ceil(Int, need / free), 1, 256))
                Rmax = max(Rmax, R)
                _s5_set(ann, me, _s5_live() + need / R)
                na = 0
                for r in 0:R-1
                    Threads.@threads :static for s in 1:S
                        d, b, small = ds[s], bufs[s], smalls[s]
                        n = 0
                        for (p, c) in d
                            k = getpauli(p, g.q)
                            g.ident[k+1] && continue
                            R > 1 && hash(setpauli(p, 0, g.q)) % UInt(R) != UInt(r) && continue
                            keep = false
                            for (j, f) in g.rows[k+1]
                                if j == k
                                    nc = c * f
                                    d[p] = nc
                                    keep = true
                                    _hw_drop(nc, eps) && push!(small, p)
                                else
                                    np = setpauli(p, j, g.q)
                                    bd = b[_hw_sh(np, S)]
                                    bd[np] = get(bd, np, zero(CT)) + c * f
                                end
                            end
                            if !keep
                                d[p] = zero(CT)
                                push!(small, p)
                            end
                            n += 1
                            if n >= 1024
                                _hw_flush!(b, inc, lk, s)
                                n = 0
                            end
                        end
                        _hw_flush!(b, inc, lk, s)
                    end
                    na += sum(length, inc)
                    Threads.@threads :static for s in 1:S
                        d, small, a = ds[s], smalls[s], inc[s]
                        for (p, c) in a
                            v = get(d, p, zero(CT)) + c
                            if _hw_drop(v, eps)
                                haskey(d, p) && delete!(d, p)
                            else
                                d[p] = v
                            end
                        end
                        empty!(a)
                        for p in small
                            haskey(d, p) && _hw_drop(d[p], eps) && delete!(d, p)
                        end
                        empty!(small)
                    end
                end
                rho = 1.25 * na / max(nd, 1) + 0.5
            end
            _s5_set(ann, me, 0.0)
            _s5_set(ann, W + me, 0.0)
            return ds, Rmax
        end
        function _s5_expect(maps::Vector{_HWMap{TT,CT}}, nq, qubits, eps, reserve, ann, W, me) where {TT,CT}
            S = Threads.nthreads()
            ds = [Dict{TT,CT}() for _ in 1:S]
            p = PauliString(nq, fill(:Z, length(qubits)), collect(Int, qubits), one(CT)).term
            ds[_hw_sh(p, S)][p] = one(CT)
            _, R = _s5_run!(maps, ds, Float64(eps), Float64(reserve), UInt(ann), Int(W), Int(me))
            v = sum(overlapwithzero(PauliSum(nq, d)) for d in ds)
            m = sum(length, ds)
            return CT <: ForwardDiff.Dual ? (ForwardDiff.value(v), collect(ForwardDiff.partials(v)), m, R) : (v, m, R)
        end
        """)
        jl_lowmem.ready = True
    return jl


class Prop:

    def __init__(self, circ, reg, c, ann=0, me=1, W=1):
        self.circ, self.reg, self.c = circ, reg, c
        self.st = hwm.stat_list(reg)
        self.jl = jl_lowmem()
        self.reserve = opt("--reserve_gb", 2.0) * 2 ** 30
        self.ann, self.me, self.W = ann, me, W
        self.mem = Mem()

    def setup(self):
        p0 = hwm.nominal(self.reg)
        self.els = hwm.elements(self.circ, self.reg, self.c)
        self.cache = {}
        for el in self.els:
            k = hwm._el_key(el)
            if k not in self.cache:
                self.cache[k] = hwm._el_ptm(el, self.c, p0, 1e-6)

    def ops(self, s, items):
        loc = {d: i for i, d in enumerate(items)}
        ops = []
        for i in hwm.light_cone(self.els, s):
            R, Gs = self.cache[hwm._el_key(self.els[i])]
            ops.append((self.els[i][0], R, {loc[d]: Gd for d, Gd in zip(self.els[i][3], Gs) if d in loc}))
        return hwm._fuse_dual(ops)

    def maps_f(self, s):
        qinds, rows = [], []
        for q_, R, _ in self.ops(s, []):
            R = np.where(np.abs(R) < 1e-14, 0.0, R)
            qinds.append([q + 1 for q in q_])
            rows.append([[(int(b), float(R[a, b])) for b in np.nonzero(R[a])[0]] for a in range(R.shape[0])])
        return self.jl._hw_build_f2(qinds, rows, self.reg.n)

    def maps_d(self, s, items):
        P = max(1, len(items))
        qinds, rows = [], []
        for q_, R, G in self.ops(s, items):
            R = np.where(np.abs(R) < 1e-14, 0.0, R)
            gl = np.zeros((P,) + R.shape)
            for d, Gd in G.items():
                gl[d] = Gd
            gl[np.abs(gl) < 1e-13] = 0.0
            rr = []
            for a in range(R.shape[0]):
                nz = np.nonzero((R[a] != 0) | np.any(gl[:, a, :] != 0, axis=0))[0]
                rr.append([(int(b), float(R[a, b]), gl[:, a, b].tolist()) for b in nz])
            qinds.append([q + 1 for q in q_])
            rows.append(rr)
        return self.jl._hw_build_d2(qinds, rows, P, self.reg.n)

    def expect(self, maps, s, eps):
        return self.jl._s5_expect(maps, self.reg.n, [q + 1 for q in s], eps, self.reserve, self.ann, self.W, self.me)

    def f(self, j, eps):
        s = self.st[j]
        t0 = time.perf_counter()
        v, m, R = self.expect(self.maps_f(s), s, eps)
        return float(v), {"stat": "-".join(map(str, s)), "f_raw": float(v), "terms_f": int(m), "passes_f": int(R),
                          "wait_f": float(self.jl.seval("_s5_wt[]")), "t_f": time.perf_counter() - t0}

    def D(self, j, eps):
        s = self.st[j]
        t0 = time.perf_counter()
        items = sorted({d for i in hwm.gate_cone(self.els, s) for d in self.els[i][3]})
        self.mem.reset()
        v, g, m, R = self.expect(self.maps_d(s, items), s, eps)
        return (items, list(g)), {"items": len(items), "terms_d": int(m), "passes_d": int(R),
                                  "wait_d": float(self.jl.seval("_s5_wt[]")), "peak_gb": self.mem.peak(),
                                  "t_d": time.perf_counter() - t0}

    def cov(self, w, eps):
        jl = jl_sum_mt()
        e = np.minimum(0.5, self.c["ro"])
        al, be = 1 - (self.c["ra"] + self.c["rb"]) * e, (self.c["rb"] - self.c["ra"]) * e
        qinds, rows = [], []
        for q_, R, _ in self.ops(w, []):
            R = np.where(np.abs(R) < 1e-14, 0.0, R)
            qinds.append([q + 1 for q in q_])
            rows.append([[(int(b), float(R[a, b])) for b in np.nonzero(R[a])[0]] for a in range(R.shape[0])])
        maps = jl._hw_build_f2(qinds, rows, self.reg.n)
        sets, cf = [], []
        for z in np.ndindex(*([2] * len(w))):
            sets.append([q + 1 for q, b in zip(w, z) if b])
            cf.append(float(np.prod([al[q] if b else be[q] for q, b in zip(w, z)])))
        v = float(jl._hw_expect_summt(maps, self.reg.n, sets, cf, eps))
        self.ncov = getattr(self, "ncov", 0) + 1
        if self.ncov % 10 == 0:
            jl.seval("GC.gc()")
        return v, {}


def warm_up():
    w = Prop(*circuit(4, 2, 0))
    w.setup()
    for j in range(2):
        w.f(j, M.EPS_F)
        w.D(j, M.EPS_D)
    w.cov(w.st[0], M.EPS_COV)


def worker(conn, spec, ann, me, W):
    warm_up()
    p = Prop(*load(spec), ctypes.addressof(ann), me, W)
    p.jl._s5_init()
    conn.send("ready")
    while True:
        job = conn.recv()
        if job is None:
            return
        step, key, eps = job
        if step == "setup":
            p.setup()
            conn.send((key, None, {}))
        else:
            conn.send((key,) + getattr(p, step)(key, eps))


class Pool:
    def __init__(self, spec, W, T):
        ctx = mp.get_context("spawn")
        self.W = W
        self.ann = ctx.RawArray(ctypes.c_double, 3 * W + 1)
        self.conns, self.procs = [], []
        os.environ["VERIQAL_THREADS"] = str(T)
        for i in range(W):
            a, b = ctx.Pipe()
            pr = ctx.Process(target=worker, args=(b, spec, self.ann, i + 1, W), daemon=True)
            pr.start()
            self.conns.append(a)
            self.procs.append(pr)
        del os.environ["VERIQAL_THREADS"]
        for c in self.conns:
            assert c.recv() == "ready"
        self.ann[3 * W] = min(psutil.virtual_memory().available, opt("--budget_gb", float("inf")) * 2 ** 30)
        print(json.dumps({"pool": [W, T], "avail_gb_at_ready": self.ann[3 * W] / 2 ** 30}), flush=True)

    def waiting(self):
        return any(self.ann[2 * self.W + i] for i in range(self.W))

    def all(self, step):
        for c in self.conns:
            c.send((step, None, None))
        for c in self.conns:
            c.recv()

    def map(self, step, keys, eps):
        out, todo, idle, busy = {}, list(keys), list(self.conns), []
        while todo or busy:
            while todo and idle and not self.waiting():
                c = idle.pop()
                c.send((step, todo.pop(0), eps))
                busy.append(c)
            for c in wait(busy, timeout=0.2):
                k, v, rec = c.recv()
                out[k] = (v, rec)
                busy.remove(c)
                idle.append(c)
        return out

    def close(self):
        for c in self.conns:
            c.send(None)
        for p in self.procs:
            p.join()


class User:

    def __init__(self, circ, reg, c):
        self.circ, self.reg, self.c, self.pool = circ, reg, c, None
        self.st = hwm.stat_list(reg)
        self.K = hwm.layout(reg)["K"]
        els = hwm.elements(circ, reg, c)
        self.order = sorted(range(len(self.st)), key=lambda j: -len(hwm.light_cone(els, self.st[j])))
        self.rec = [{} for _ in self.st]

    def f(self, eps):
        self.pool.all("setup")
        self.raw = np.zeros(len(self.st))
        for j, (v, rec) in self.pool.map("f", self.order, eps).items():
            self.raw[j] = v
            self.rec[j].update(rec)
            print(json.dumps({"step": "f", "j": j, **self.rec[j]}), flush=True)

    def D(self, eps):
        self.pool.all("setup")
        self.graw = np.zeros((len(self.st), self.K))
        for j, ((items, g), rec) in self.pool.map("D", self.order, eps).items():
            for i, d in enumerate(items):
                self.graw[j, d] = g[i]
            self.rec[j].update(rec)
            print(json.dumps({"step": "D", "j": j, **self.rec[j]}), flush=True)
        self.fv, self.Dm = M.measured_fD(self.raw, self.graw, self.reg, self.c)

    def cov(self, eps):
        self.pool.all("setup")
        W = M.products(self.reg, self.circ, self.c)
        els = hwm.elements(self.circ, self.reg, self.c)
        W = sorted(W, key=lambda w: -len(hwm.light_cone(els, w)))
        self.prod = {w: v for w, (v, _) in self.pool.map("cov", W, eps).items()}
        return len(W)

    def cal(self, rng):
        ns = len(self.st)
        Lc = np.linalg.cholesky(M.shot_cov(self.st, self.fv, self.prod) / SHOTS)
        m_cal = np.clip(self.fv + rng.normal(size=(N_CAL, ns)) @ Lc.T, -1, 1)
        s_tr = rng.uniform(0, 1, (N_TRAIN, self.K + self.reg.n))
        m_tr = np.clip(self.fv + (1 - s_tr) @ self.Dm + rng.normal(size=(N_TRAIN, ns)) @ Lc.T, -1, 1)
        M.detect(self.fv, self.Dm, SHOTS, m_cal, m_tr, {})

    def judge(self):
        M.features(self.fv, self.Dm, self.fv, SHOTS)


def run_approx(n, L, ci, eps_f, eps_d, steps=None, eps_cov=M.EPS_COV):
    circ, reg, c = circuit(n, L, ci)
    u = User(circ, reg, c)
    u.raw = np.zeros(len(u.st))
    rng = np.random.default_rng([6, n, L, ci])
    t, info = {}, {"n_stats": len(u.st), "items": u.K + n}
    pools = {"f": (1, PROP_THREADS), "D": (1, PROP_THREADS), "cov": (WORKERS, THREADS)}
    for name, fn in [("f", lambda: u.f(eps_f)), ("D", lambda: u.D(eps_d)), ("cov", lambda: u.cov(eps_cov)),
                     ("cal", lambda: u.cal(rng)), ("judge", u.judge)]:
        if steps and name not in steps:
            continue
        if name in pools:
            u.pool = Pool((n, L, ci), *pools[name])
        mem.reset()
        t0 = time.perf_counter()
        r = fn()
        t[name] = time.perf_counter() - t0
        info.setdefault("peak_gb", {})[name] = mem.peak()
        if name in pools:
            u.pool.close()
        print(json.dumps({"done": name, "time": t[name]}), flush=True)
        if name == "cov":
            info["products"] = r
    if steps:
        np.savez(OUT[:-5] + ".npz", **{k: getattr(u, k) for k in ("raw", "graw") if hasattr(u, k)})
    return t, info, u.rec


def sims(circ, reg, c, S, R, max_sims):
    k = len(S) if max_sims is None else min(len(S), max_sims)
    p0 = hwm.nominal(reg)
    t0 = time.perf_counter()
    P = np.array([hwm.exact_probs(circ, reg, c, p0 * s, r) for s, r in zip(S[:k], R[:k])])
    return P, (time.perf_counter() - t0) / k * (len(S) - k)


def run_exact(n, L, ci, max_sims, eps_f, eps_d):
    circ, reg, c = circuit(n, L, ci)
    st = hwm.stat_list(reg)
    K = hwm.layout(reg)["K"]
    X = hwm.signs(reg)
    rng = np.random.default_rng([6, n, L, ci])
    f, D = hwm.pauli_fD(circ, reg, c, eps_f, eps_grad=eps_d)[:2]
    t, extra = {}, {}
    t0 = time.perf_counter()
    p = sims(circ, reg, c, np.ones((1, K)), np.ones((1, n)), None)[0][0]
    t["f"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    h = 1e-3
    S = np.ones((1 + 2 * (K + n), K + n))
    for k in range(K + n):
        S[1 + 2 * k, k], S[2 + 2 * k, k] = 1 + h, 1 - h
    _, extra["D"] = sims(circ, reg, c, S[:, :K], S[:, K:], max_sims)
    t["D"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    s_tr = rng.uniform(0, 1, (N_TRAIN, K + n))
    train, extra["cal"] = sims(circ, reg, c, s_tr[:, :K], s_tr[:, K:], max_sims)
    m_cal = M.sample(rng, p, X, SHOTS, N_CAL)
    m_tr = np.array([M.sample(rng, q, X, SHOTS, 1)[0] for q in train])
    m_tr = np.concatenate([m_tr, m_tr[rng.integers(len(m_tr), size=N_TRAIN - len(m_tr))]])
    M.detect(f, D, SHOTS, m_cal, m_tr, {})
    t["cal"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    M.features(f, D, f, SHOTS)
    t["judge"] = time.perf_counter() - t0
    return t, {"n_stats": len(st), "items": K + n, "extrapolated_s": extra}, []


def warm_up_main(method, eps_f, eps_d):
    if method == "exact":
        run_exact(4, 2, 0, 3, eps_f, eps_d)
        return
    circ, reg, c = circuit(4, 2, 0)
    u = User(circ, reg, c)
    w = Prop(circ, reg, c)
    w.setup()
    u.raw = np.array([w.f(j, eps_f)[0] for j in range(len(u.st))])
    u.graw = np.zeros((len(u.st), u.K))
    u.fv, u.Dm = M.measured_fD(u.raw, u.graw, reg, c)
    u.prod = {}
    u.cal(np.random.default_rng(0))
    u.judge()


if __name__ == "__main__":
    a = sys.argv
    n, L, ci, method, out = int(a[1]), int(a[2]), int(a[3]), a[4], a[5]
    OUT = out
    eps_f, eps_d, eps_cov = opt("--eps_f", M.EPS_F), opt("--eps_d", M.EPS_D), opt("--eps_cov", M.EPS_COV)
    steps = opt("--steps", "").split(",") if "--steps" in a else None
    max_sims = int(opt("--max_sims", 0)) or None
    avail = psutil.virtual_memory().available / 2 ** 30
    warm_up_main(method, eps_f, eps_d)
    mem = Mem(tree=True, dt=0.02)
    if method == "exact":
        t, info, rec = run_exact(n, L, ci, max_sims, eps_f, eps_d)
    else:
        t, info, rec = run_approx(n, L, ci, eps_f, eps_d, steps, eps_cov)
    res = {"n": n, "L": L, "circuit": ci, "method": method, "eps_f": eps_f, "eps_d": eps_d, "eps_cov": eps_cov, "steps": steps, "workers": WORKERS,
           "threads": THREADS, "prop_threads": PROP_THREADS, "reserve_gb": opt("--reserve_gb", 2.0), "avail_gb_at_start": avail, "time": t,
           "time_total": sum(t.values()), "peak_total_gb": mem.top / 2 ** 30, **info}
    passes = [max(r.get("passes_f", 1), r.get("passes_d", 1)) for r in rec]
    res.update(mas_stats=sum(p > 1 for p in passes), mas_max_passes=max(passes, default=1),
               wait_stats=sum(r.get("wait_f", 0) + r.get("wait_d", 0) > 0 for r in rec),
               wait_s=sum(r.get("wait_f", 0) + r.get("wait_d", 0) for r in rec))
    if "extrapolated_s" in info:
        res["time_total"] += sum(info["extrapolated_s"].values())
    json.dump({**res, "stats": rec}, open(out, "w"), indent=1)
    print(json.dumps(res), flush=True)
