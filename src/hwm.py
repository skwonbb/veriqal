import re
import time

import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import CZGate, UnitaryGate
from qiskit.converters import circuit_to_dag
from qiskit.transpiler import CouplingMap
from qiskit_aer import AerSimulator
from qiskit_aer.noise import depolarizing_error, pauli_error, thermal_relaxation_error

from qiskit.quantum_info import PTM, Operator, SuperOp

HW_BASIS = ["cz", "sx", "rz", "x"]
SIM = AerSimulator(method="density_matrix")
SIM.set_options(max_parallel_threads=1)


class Region:
    def __init__(self, qubits, edges, directed=None):
        self.directed = directed
        self.qubits = list(qubits)
        self.n = len(self.qubits)
        self.edges = [tuple(sorted(e)) for e in edges]
        self.E = len(self.edges)
        self.eidx = {e: i for i, e in enumerate(self.edges)}

    @staticmethod
    def from_physical(b, phys):
        loc = {p: i for i, p in enumerate(phys)}
        edges = {tuple(sorted((loc[a], loc[c]))) for a, c in b.coupling_map.get_edges() if a in loc and c in loc}
        return Region(phys, sorted(edges))

    @staticmethod
    def chain(n):
        return Region(range(n), [(i, i + 1) for i in range(n - 1)])

    def coupling(self):
        if self.directed is not None:
            return CouplingMap([list(e) for e in self.directed])
        return CouplingMap([list(e) for e in self.edges] + [[e[1], e[0]] for e in self.edges])

    def coloring(self):
        col, used = {}, {q: set() for q in range(self.n)}
        for e in self.edges:
            k = 0
            while k in used[e[0]] or k in used[e[1]]:
                k += 1
            col[e] = k
            used[e[0]].add(k)
            used[e[1]].add(k)
        return [[e for e in self.edges if col[e] == k] for k in range(max(col.values()) + 1)]


def _channel_ptm(gate_matrix, err):
    ch = SuperOp(Operator(gate_matrix))
    if err is not None:
        ch = ch.compose(SuperOp(err))
    R = np.real(PTM(ch).data)
    R[np.abs(R) < 1e-14] = 0.0
    return R


def zz_table(b, pr=None):
    edges = {tuple(sorted(e)) for e in b.coupling_map.get_edges()}
    out = {}
    for x in (pr or b.properties()).general:
        m = re.fullmatch(r"zz_(\d+)", x.name)
        if not m:
            continue
        d = m.group(1)
        cand = [tuple(sorted((int(d[:k]), int(d[k:])))) for k in range(1, len(d)) if not (d[k] == "0" and k < len(d) - 1)]
        cand = [p for p in cand if p in edges]
        if len(cand) == 1:
            out[cand[0]] = x.value * 1e9
    return out


def snapshot(b, reg, pr=None):
    t = b.target
    pr = pr or b.properties()
    ph = reg.qubits

    def qprop(q, name):
        try:
            return pr.qubit_property(q, name)[0]
        except Exception:
            return 0.0

    g2 = "cz" if "cz" in t.operation_names else "ecr"

    def cz(e, attr):
        a, c = ph[e[0]], ph[e[1]]
        ps = [t[g2].get(x) for x in ((a, c), (c, a))]
        return min(getattr(p, attr) for p in ps if p is not None and getattr(p, attr) is not None)

    ro = np.array([t["measure"][(q,)].error for q in ph])
    zz = zz_table(b, pr)
    T1 = np.array([t.qubit_properties[q].t1 for q in ph])
    T2r = [t.qubit_properties[q].t2 for q in ph]
    return {"device": b.name, "qubits": ph, "edges": reg.edges, "time": time.strftime("%Y-%m-%d %H:%M:%S"),
            "e1": np.array([t["sx"][(q,)].error for q in ph]), "ex": np.array([t["x"][(q,)].error for q in ph]),
            "e2": np.array([cz(e, "error") for e in reg.edges]), "ro": ro,
            "ra": np.array([qprop(q, "prob_meas1_prep0") for q in ph]) / ro,
            "rb": np.array([qprop(q, "prob_meas0_prep1") for q in ph]) / ro,
            "T1": T1, "T2": np.array([min(t2 if t2 else t1, 2 * t1) for t1, t2 in zip(T1, T2r)]),
            "init": np.array([qprop(q, "init_error") for q in ph]),
            "zz": np.array([zz.get(tuple(sorted((ph[a], ph[c]))), 0.0) for a, c in reg.edges]),
            "dsx": np.array([t["sx"][(q,)].duration for q in ph]), "dx": np.array([t["x"][(q,)].duration for q in ph]),
            "dcz": np.array([cz(e, "duration") for e in reg.edges])}


def load_region(base, n, which="best", qubits=None):
    import csv
    import json
    qrows = {int(r["qubit"]): r for r in csv.DictReader(open(f"{base}_qubits.csv"))}
    erows = {(int(r["q0"]), int(r["q1"])): r for r in csv.DictReader(open(f"{base}_edges.csv"))}
    meta = json.load(open(f"{base}_regions.json"))
    ph = qubits if qubits is not None else meta["regions"][str(n)][which]["qubits"]
    loc = {p: i for i, p in enumerate(ph)}
    edges = sorted(tuple(sorted((loc[a], loc[c]))) for (a, c), r in erows.items()
                   if a in loc and c in loc and float(r["cz_error"]) < meta["broken_threshold"])
    reg = Region(ph, edges)
    q = lambda k: np.array([float(qrows[p][k]) for p in ph])
    e = lambda k: np.array([float(erows[tuple(sorted((ph[a], ph[c])))][k]) for a, c in reg.edges])
    ro, T1 = q("readout_error"), q("T1")
    c = {"device": meta["device"], "qubits": ph, "edges": reg.edges, "time": meta["calibration"],
         "e1": q("sx_error"), "ex": q("x_error"), "e2": e("cz_error"), "ro": ro,
         "ra": np.nan_to_num(q("prob_meas1_prep0")) / ro, "rb": np.nan_to_num(q("prob_meas0_prep1")) / ro,
         "T1": T1, "T2": np.minimum(q("T2"), 2 * T1), "init": np.nan_to_num(q("init_error")), "zz": e("zz_hz"),
         "dsx": q("sx_duration"), "dx": q("x_duration"), "dcz": e("cz_duration")}
    return reg, c


def layout(reg):
    n, E = reg.n, reg.E
    names = ([f"1q_{q}" for q in range(n)] + [f"2q_{e}" for e in range(E)] + [f"T_{q}" for q in range(n)] +
             [f"zz_{e}" for e in range(E)] + [f"init_{q}" for q in range(n)])
    off = {"1q": 0, "2q": n, "T": n + E, "zz": 2 * n + E, "init": 2 * n + 2 * E}
    return {"names": names + [f"ro_{q}" for q in range(n)], "off": off, "K": len(names)}


def nominal(reg):
    return np.ones(layout(reg)["K"])


def elements(circ, reg, c):
    o = layout(reg)["off"]
    els = [((q,), "init", {}, [o["init"] + q]) for q in range(reg.n)]
    for layer in circuit_to_dag(circ).layers():
        ops = [(n.op, tuple(circ.find_bit(x).index for x in n.qargs)) for n in layer["graph"].op_nodes()]
        ops = [(op, qs) for op, qs in ops if op.name not in ("barrier", "measure")]
        if not ops:
            continue
        dur, busy, czs = [], set(), set()
        for op, qs in ops:
            if op.name == "rz":
                dur.append(0.0)
                els.append((qs, "u", {"mat": op.to_matrix()}, []))
            elif op.name in ("sx", "x"):
                q = qs[0]
                d = c["dsx"][q] if op.name == "sx" else c["dx"][q]
                dur.append(d)
                els.append((qs, "g1", {"mat": np.array(op.to_matrix()), "name": op.name, "t": d}, [o["1q"] + q, o["T"] + q]))
            elif op.name in ("cz", "ecr"):
                e = reg.eidx[tuple(sorted(qs))]
                d = c["dcz"][e]
                dur.append(d)
                czs.add(e)
                info = {"t": d, "e": e} if op.name == "cz" else {"t": d, "e": e, "mat": np.array(op.to_matrix())}
                els.append((qs, "cz", info, [o["2q"] + e, o["T"] + qs[0], o["T"] + qs[1]]))
            else:
                raise ValueError(op.name)
            busy |= set(qs)
        t = max(dur)
        if t <= 0:
            continue
        for q in range(reg.n):
            if q not in busy:
                els.append(((q,), "idle", {"t": t}, [o["T"] + q]))
        for e, (a, b) in enumerate(reg.edges):
            if e not in czs and c["zz"][e] != 0:
                els.append(((a, b), "zz", {"t": t, "e": e}, [o["zz"] + e]))
    return els


def _relax(c, q, sT, t):
    return thermal_relaxation_error(c["T1"][q] / sT, c["T2"][q] / sT, t) if sT > 0 else None


def channel(el, c, p):
    qs, kind, info, deps = el
    if kind == "init":
        pr = min(0.5, c["init"][qs[0]] * p[deps[0]])
        return np.eye(2), pauli_error([("X", pr), ("I", 1 - pr)])
    if kind == "u":
        return info["mat"], None
    if kind == "g1":
        q = qs[0]
        e = (c["e1"] if info["name"] == "sx" else c["ex"])[q] * p[deps[0]]
        err = depolarizing_error(min(1.0, 2 * e), 1)
        r = _relax(c, q, p[deps[1]], info["t"])
        if r is not None:
            err = err.compose(r)
        return info["mat"], err
    if kind == "cz":
        e = c["e2"][info["e"]] * p[deps[0]]
        err = depolarizing_error(min(1.0, 4 / 3 * e), 2)
        ra = _relax(c, qs[0], p[deps[1]], info["t"])
        rb = _relax(c, qs[1], p[deps[2]], info["t"])
        if ra is not None or rb is not None:
            ida = thermal_relaxation_error(1, 1, 0)
            err = err.compose((ra or ida).expand(rb or ida))
        return info.get("mat", CZGate().to_matrix()), err
    if kind == "idle":
        return np.eye(2), _relax(c, qs[0], p[deps[0]], info["t"])
    if kind == "zz":
        a = 2 * np.pi * c["zz"][info["e"]] * p[deps[0]] * info["t"]
        return np.diag([1, 1, 1, np.exp(-1j * a)]), None
    raise ValueError(kind)


def stat_list(reg):
    return [(q,) for q in range(reg.n)] + list(reg.edges)


def readout_apply(raw, reg, c, ro_scale=None):
    e = np.minimum(0.5, c["ro"] * (1.0 if ro_scale is None else ro_scale))
    a, b = c["ra"] * e, c["rb"] * e
    al, be = 1 - a - b, b - a
    st = stat_list(reg)
    single = {s[0]: raw[i] for i, s in enumerate(st) if len(s) == 1}
    out = np.empty(len(raw))
    for i, s in enumerate(st):
        if len(s) == 1:
            out[i] = al[s[0]] * raw[i] + be[s[0]]
        else:
            u, v = s
            out[i] = al[u] * al[v] * raw[i] + al[u] * be[v] * single[u] + be[u] * al[v] * single[v] + be[u] * be[v]
    return out


def exact_probs(circ, reg, c, p, ro_scale=None):
    qc = QuantumCircuit(reg.n)
    for el in elements(circ, reg, c):
        U, err = channel(el, c, p)
        qs = list(el[0])
        if el[1] in ("u", "g1", "cz", "zz"):
            qc.append(UnitaryGate(U), qs)
        if err is not None:
            qc.append(err.to_instruction(), qs)
    qc.save_density_matrix()
    rho = SIM.run(qc).result().data()["density_matrix"]
    pr = np.clip(np.real(np.diag(np.asarray(rho))), 0, None)
    e = np.minimum(0.5, c["ro"] * (1.0 if ro_scale is None else ro_scale))
    t = pr.reshape([2] * reg.n)
    for q in range(reg.n):
        a, b = c["ra"][q] * e[q], c["rb"][q] * e[q]
        M = np.array([[1 - a, b], [a, 1 - b]])
        ax = reg.n - 1 - q
        t = np.moveaxis(np.tensordot(M, t, axes=([1], [ax])), 0, ax)
    pr = t.reshape(-1)
    return pr / pr.sum()


def signs(reg):
    idx = np.arange(2 ** reg.n)
    zs = 1 - 2 * ((idx[:, None] >> np.arange(reg.n)[None, :]) & 1)
    return np.stack([np.prod(zs[:, list(s)], axis=1) for s in stat_list(reg)], 1)


def _jl():
    from juliacall import Main as jl
    if not hasattr(_jl, "ready"):
        jl.seval("using PauliPropagation, ForwardDiff")
        jl.seval("""
        function _hw_build(qinds_list, rows_list, P)
            mk(v, g) = ForwardDiff.Dual{Nothing}(v, g...)
            D = typeof(mk(1.0, zeros(P)))
            gates = Gate[]
            for (qinds, rows) in zip(qinds_list, rows_list)
                tm = Vector{Vector{Tuple{UInt8, D}}}(undef, length(rows))
                for (i, r) in enumerate(rows)
                    tm[i] = [(UInt8(j), mk(Float64(v), Float64.(g))) for (j, v, g) in r]
                end
                push!(gates, TransferMapGate(tm, collect(Int, qinds)))
            end
            return gates
        end
        function PauliPropagation.add!(psum::Dict{TT,CT1}, pstr::TT, coeff::CT2) where {TT,CT1,CT2<:ForwardDiff.Dual}
            iszero(coeff) && return psum
            if haskey(psum, pstr)
                nc = psum[pstr] + coeff
                if iszero(nc)
                    delete!(psum, pstr)
                else
                    psum[pstr] = nc
                end
            else
                psum[pstr] = coeff
            end
            return psum
        end
        function PauliPropagation.set!(psum::Dict{TT,CT1}, pstr::TT, coeff::CT2) where {TT,CT1,CT2<:ForwardDiff.Dual}
            if iszero(coeff)
                delete!(psum, pstr)
            else
                psum[pstr] = coeff
            end
            return psum
        end
        function PauliPropagation.truncatemincoeff(coeff::ForwardDiff.Dual, min_abs_coeff::Real)
            return abs(ForwardDiff.value(coeff)) + sum(abs, ForwardDiff.partials(coeff)) < min_abs_coeff
        end
        function _hw_build_f(qinds_list, rows_list)
            gates = Gate[]
            for (qinds, rows) in zip(qinds_list, rows_list)
                tm = Vector{Vector{Tuple{UInt8, Float64}}}(undef, length(rows))
                for (i, r) in enumerate(rows)
                    tm[i] = [(UInt8(j), Float64(v)) for (j, v) in r]
                end
                push!(gates, TransferMapGate(tm, collect(Int, qinds)))
            end
            return gates
        end
        function _hw_expect_f(circ, nq, qubits, eps)
            pstr = PauliString(nq, fill(:Z, length(qubits)), collect(Int, qubits), 1.0)
            psum = propagate(circ, pstr; min_abs_coeff=eps)
            return (overlapwithzero(psum), length(psum))
        end
        struct _HWMap{TT,CT}
            q::Vector{Int}
            rows::Vector{Vector{Tuple{TT,CT}}}
            ident::Vector{Bool}
        end
        _hw_drop(c::Float64, eps) = abs(c) < eps || iszero(c)
        _hw_drop(c::ForwardDiff.Dual, eps) = PauliPropagation.truncatemincoeff(c, eps) || iszero(c)
        _hw_isone(c::Float64) = c == 1.0
        _hw_isone(c::ForwardDiff.Dual) = ForwardDiff.value(c) == 1.0 && all(iszero, ForwardDiff.partials(c))
        function _hw_maps(qinds_list, rr_list, TT, CT)
            maps = _HWMap{TT,CT}[]
            for (qinds, rr) in zip(qinds_list, rr_list)
                id = [length(r) == 1 && r[1][1] == i - 1 && _hw_isone(r[1][2]) for (i, r) in enumerate(rr)]
                push!(maps, _HWMap{TT,CT}(collect(Int, qinds), rr, id))
            end
            return maps
        end
        function _hw_build_f2(qinds_list, rows_list, nq)
            TT = PauliPropagation.getinttype(nq)
            rr = [[[(TT(j), Float64(v)) for (j, v) in r] for r in rows] for rows in rows_list]
            return _hw_maps(qinds_list, rr, TT, Float64)
        end
        function _hw_build_d2(qinds_list, rows_list, P, nq)
            TT = PauliPropagation.getinttype(nq)
            mk(v, g) = ForwardDiff.Dual{Nothing}(v, g...)
            CT = typeof(mk(1.0, zeros(P)))
            rr = [[[(TT(j), mk(Float64(v), Float64.(g))) for (j, v, g) in r] for r in rows] for rows in rows_list]
            return _hw_maps(qinds_list, rr, TT, CT)
        end
        function _hw_expect_f2(maps, nq, qubits, eps)
            psum = PauliSum(PauliString(nq, fill(:Z, length(qubits)), collect(Int, qubits), 1.0))
            _hw_run2!(maps, psum.terms, Float64(eps))
            return (overlapwithzero(psum), length(psum.terms))
        end
        function _hw_expect_d2(maps::Vector{_HWMap{TT,CT}}, nq, qubits, eps) where {TT,CT}
            psum = PauliSum(PauliString(nq, fill(:Z, length(qubits)), collect(Int, qubits), one(CT)))
            _hw_run2!(maps, psum.terms, Float64(eps))
            v = overlapwithzero(psum)
            return (ForwardDiff.value(v), collect(ForwardDiff.partials(v)), length(psum.terms))
        end
        function _hw_run2!(maps::Vector{_HWMap{TT,CT}}, d::Dict{TT,CT}, eps::Float64) where {TT,CT}
            aux = Dict{TT,CT}()
            small = TT[]
            for g in Iterators.reverse(maps)
                for (p, c) in d
                    k = getpauli(p, g.q)
                    g.ident[k+1] && continue
                    keep = false
                    for (j, f) in g.rows[k+1]
                        if j == k
                            nc = c * f
                            d[p] = nc
                            keep = true
                            _hw_drop(nc, eps) && push!(small, p)
                        else
                            np = setpauli(p, j, g.q)
                            aux[np] = get(aux, np, zero(CT)) + c * f
                        end
                    end
                    if !keep
                        d[p] = zero(CT)
                        push!(small, p)
                    end
                end
                for (p, c) in aux
                    v = get(d, p, zero(CT)) + c
                    if _hw_drop(v, eps)
                        haskey(d, p) && delete!(d, p)
                    else
                        d[p] = v
                    end
                end
                for p in small
                    v = get(d, p, zero(CT))
                    _hw_drop(v, eps) && delete!(d, p)
                end
                empty!(aux)
                empty!(small)
            end
            return d
        end
        _hw_sh(p, S) = Int(hash(p) % UInt(S)) + 1
        function _hw_flush!(b::Vector{Dict{TT,CT}}, inc, lk, s) where {TT,CT}
            S = length(b)
            for i in 0:S-1
                r = mod1(s + i, S)
                bd = b[r]
                isempty(bd) && continue
                lock(lk[r])
                try
                    a = inc[r]
                    for (p, c) in bd
                        a[p] = get(a, p, zero(CT)) + c
                    end
                finally
                    unlock(lk[r])
                end
                empty!(bd)
            end
        end
        function _hw_run2mt!(maps::Vector{_HWMap{TT,CT}}, ds::Vector{Dict{TT,CT}}, eps::Float64) where {TT,CT}
            S = length(ds)
            inc = [Dict{TT,CT}() for _ in 1:S]
            lk = [ReentrantLock() for _ in 1:S]
            bufs = [[Dict{TT,CT}() for _ in 1:S] for _ in 1:S]
            smalls = [TT[] for _ in 1:S]
            for g in Iterators.reverse(maps)
                Threads.@threads :static for s in 1:S
                    d, b, small = ds[s], bufs[s], smalls[s]
                    n = 0
                    for (p, c) in d
                        k = getpauli(p, g.q)
                        g.ident[k+1] && continue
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
            return ds
        end
        function _hw_runmt(maps::Vector{_HWMap{TT,CT}}, nq, qubits, eps) where {TT,CT}
            S = Threads.nthreads()
            ds = [Dict{TT,CT}() for _ in 1:S]
            p = PauliString(nq, fill(:Z, length(qubits)), collect(Int, qubits), one(CT)).term
            ds[_hw_sh(p, S)][p] = one(CT)
            _hw_run2mt!(maps, ds, Float64(eps))
            return sum(overlapwithzero(PauliSum(nq, d)) for d in ds), sum(length, ds)
        end
        _hw_expect_f2mt(maps, nq, qubits, eps) = _hw_runmt(maps, nq, qubits, eps)
        function _hw_expect_d2mt(maps, nq, qubits, eps)
            v, m = _hw_runmt(maps, nq, qubits, eps)
            return (ForwardDiff.value(v), collect(ForwardDiff.partials(v)), m)
        end
        const _HW_DROPPED = Ref(0.0)
        function _hw_expect_fb(circ, nq, qubits, eps)
            _HW_DROPPED[] = 0.0
            trunc(pstr, c) = abs(c) < eps ? (_HW_DROPPED[] += abs(c); true) : false
            pstr = PauliString(nq, fill(:Z, length(qubits)), collect(Int, qubits), 1.0)
            psum = propagate(circ, pstr; min_abs_coeff=0.0, customtruncfunc=trunc)
            return (overlapwithzero(psum), length(psum), _HW_DROPPED[])
        end
        function _hw_expect(circ, nq, qubits, eps, P)
            one = ForwardDiff.Dual{Nothing}(1.0, zeros(P)...)
            pstr = PauliString(nq, fill(:Z, length(qubits)), collect(Int, qubits), one)
            psum = propagate(circ, pstr; min_abs_coeff=eps)
            v = overlapwithzero(psum)
            return (ForwardDiff.value(v), collect(ForwardDiff.partials(v)), length(psum))
        end
        """)
        _jl.ready = True
    return jl


def _el_key(el):
    qs, kind, info, deps = el
    if kind == "u":
        return (kind, qs, info["mat"].tobytes())
    if kind == "g1":
        return (kind, qs, info["name"], info["mat"].tobytes(), info["t"])
    return (kind, qs, info.get("t"), info.get("e"))


def _el_ptm(el, c, p0, h):
    R = _channel_ptm(*channel(el, c, p0))
    Gs = []
    for d in el[3]:
        pp, pm = p0.copy(), p0.copy()
        pp[d] += h
        pm[d] -= h
        Gs.append((_channel_ptm(*channel(el, c, pp)) - _channel_ptm(*channel(el, c, pm))) / (2 * h))
    return R, Gs


def light_cone(els, qubits):
    cone, keep = set(qubits), []
    for i in range(len(els) - 1, -1, -1):
        qs = els[i][0]
        if cone & set(qs):
            keep.append(i)
            if len(qs) > 1:
                cone |= set(qs)
    return keep[::-1]


def gate_cone(els, qubits):
    cone, keep = set(qubits), []
    for i in range(len(els) - 1, -1, -1):
        qs, kind = els[i][0], els[i][1]
        if cone & set(qs):
            if kind == "zz" and not set(qs) <= cone:
                continue
            keep.append(i)
            if len(qs) > 1:
                cone |= set(qs)
    return keep[::-1]


def _fuse_dual(ops):
    out, pend = [], {}
    for qs, R, G in ops:
        if len(qs) == 1:
            q = qs[0]
            if q in pend:
                R1, G1 = pend[q]
                Gn = {d: R @ g for d, g in G1.items()}
                for d, g in G.items():
                    Gn[d] = Gn.get(d, 0) + g @ R1
                pend[q] = (R @ R1, Gn)
            else:
                pend[q] = (R, dict(G))
            continue
        a, b = qs
        (Ra, Ga), (Rb, Gb) = pend.pop(a, (np.eye(4), {})), pend.pop(b, (np.eye(4), {}))
        K = np.kron(Rb, Ra)
        GK = {d: np.kron(g, Ra) for d, g in Gb.items()}
        for d, g in Ga.items():
            GK[d] = GK.get(d, 0) + np.kron(Rb, g)
        Gn = {d: R @ g for d, g in GK.items()}
        for d, g in G.items():
            Gn[d] = Gn.get(d, 0) + g @ K
        out.append((qs, R @ K, Gn))
    for q, (R, G) in pend.items():
        out.append(((q,), R, G))
    return out


def pauli_fD(circ, reg, c, eps, h=1e-6, verbose=False, eps_grad=None, engine=2, stats=None, fuse=True, on_stat=None):
    jl = _jl()
    mt = engine == 2 and jl.seval("Threads.nthreads()") > 1
    K = layout(reg)["K"]
    p0 = nominal(reg)
    els = elements(circ, reg, c)
    cache = {}
    for el in els:
        if _el_key(el) not in cache:
            cache[_el_key(el)] = _el_ptm(el, c, p0, h)
    st = stat_list(reg) if stats is None else stats
    raw, graw, info = np.zeros(len(st)), np.zeros((len(st), K)), {"max_terms": 0, "cone": [], "t_stat": []}
    t0 = time.perf_counter()
    for j, s in enumerate(st):
        ts = time.perf_counter()
        keep = light_cone(els, s)
        params = sorted({d for i in gate_cone(els, s) for d in els[i][3]})
        loc = {d: i for i, d in enumerate(params)}
        P = max(1, len(params))
        ops = []
        for i in keep:
            R, Gs = cache[_el_key(els[i])]
            ops.append((els[i][0], R, {loc[d]: Gd for d, Gd in zip(els[i][3], Gs) if d in loc}))
        if fuse:
            ops = _fuse_dual(ops)
        qinds, rows, rows_f = [], [], []
        for q_, R, G in ops:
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
            rows_f.append([[(int(b), float(R[a, b])) for b in np.nonzero(R[a])[0]] for a in range(R.shape[0])])
        t1 = time.perf_counter()
        qs = [q + 1 for q in s]
        if engine == 2:
            cj = jl._hw_build_d2(qinds, rows, P, reg.n)
            v, g, m = (jl._hw_expect_d2mt if mt else jl._hw_expect_d2)(cj, reg.n, qs, eps if eps_grad is None else eps_grad)
        else:
            cj = jl._hw_build(qinds, rows, P)
            v, g, m = jl._hw_expect(cj, reg.n, qs, eps if eps_grad is None else eps_grad, P)
        info.setdefault("t_dual", 0.0)
        info["t_dual"] += time.perf_counter() - t1
        if eps_grad is not None:
            t1 = time.perf_counter()
            if engine == 2:
                v, mf = (jl._hw_expect_f2mt if mt else jl._hw_expect_f2)(jl._hw_build_f2(qinds, rows_f, reg.n), reg.n, qs,
                                                                            eps)
            else:
                v, mf = jl._hw_expect_f(jl._hw_build_f(qinds, rows_f), reg.n, qs, eps)
            info.setdefault("t_value", 0.0)
            info["t_value"] += time.perf_counter() - t1
            m = max(int(m), int(mf))
        raw[j] = v
        g = np.array(g)
        for d, i in loc.items():
            graw[j, d] = g[i]
        info["max_terms"] = max(info["max_terms"], int(m))
        info["cone"].append(len(params))
        info["t_stat"].append(time.perf_counter() - ts)
        if on_stat is not None:
            on_stat(j, raw[j], graw[j], int(m))
        if verbose:
            print(f"stat {j}/{len(st)} cone items {len(params)} terms {m} {time.perf_counter() - t0:.1f}s", flush=True)
    info["time_s"] = time.perf_counter() - t0
    if stats is not None:
        return raw, graw, info
    f = readout_apply(raw, reg, c)
    single = {s[0]: i for i, s in enumerate(st) if len(s) == 1}
    e = np.minimum(0.5, c["ro"])
    a_, b_ = c["ra"] * e, c["rb"] * e
    al, be = 1 - a_ - b_, b_ - a_
    D = np.zeros((K + reg.n, len(st)))
    for k in range(K):
        dr = graw[:, k]
        for i, s in enumerate(st):
            if len(s) == 1:
                D[k, i] = -al[s[0]] * dr[i]
            else:
                u, v = s
                D[k, i] = -(al[u] * al[v] * dr[i] + al[u] * be[v] * dr[single[u]] + be[u] * al[v] * dr[single[v]])
    for q in range(reg.n):
        rp, rm = np.ones(reg.n), np.ones(reg.n)
        rp[q], rm[q] = 1 + 1e-5, 1 - 1e-5
        D[K + q] = -(readout_apply(raw, reg, c, rp) - readout_apply(raw, reg, c, rm)) / 2e-5
    info["time_s"] = time.perf_counter() - t0
    return f, D, info


def qml_pairwise(reg, L, rng):
    qc = QuantumCircuit(reg.n)
    cols = reg.coloring()
    for q in range(reg.n):
        qc.ry(rng.uniform(0, np.pi), q)
    for l in range(L):
        for q in range(reg.n):
            qc.u(*rng.uniform(0, 2 * np.pi, 3), q)
        for a, b in cols[l % len(cols)]:
            qc.cu(*rng.uniform(0, 2 * np.pi, 3), 0, a, b)
    return qc


def random_pairwise(reg, L, rng):
    qc = QuantumCircuit(reg.n)
    cols = reg.coloring()
    for l in range(L):
        for q in range(reg.n):
            qc.u(*rng.uniform(0, 2 * np.pi, 3), q)
        for a, b in cols[l % len(cols)]:
            qc.cx(a, b)
    return qc


def qml_linear(reg, L, rng):
    qc = QuantumCircuit(reg.n)
    for q in range(reg.n):
        qc.ry(rng.uniform(0, np.pi), q)
    for _ in range(L):
        for q in range(reg.n):
            qc.u(*rng.uniform(0, 2 * np.pi, 3), q)
        for a, b in reg.edges:
            qc.cu(*rng.uniform(0, 2 * np.pi, 3), 0, a, b)
    return qc


def random_linear(reg, L, rng):
    qc = QuantumCircuit(reg.n)
    for _ in range(L):
        for q in range(reg.n):
            qc.u(*rng.uniform(0, 2 * np.pi, 3), q)
        for a, b in reg.edges:
            qc.cx(a, b)
    return qc


FAMILIES = {"qml": qml_pairwise, "random": random_pairwise, "qml_linear": qml_linear, "random_linear": random_linear}


def logical_circuit(reg, L, seed, family="qml"):
    gen = FAMILIES[family]
    return transpile(gen(reg, L, np.random.default_rng(seed)), basis_gates=HW_BASIS, coupling_map=reg.coupling(),
                     initial_layout=list(range(reg.n)), optimization_level=1, seed_transpiler=0)
