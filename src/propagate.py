import os
import time

import numpy as np

import hwm


def ptms(els, keep, cache):
    return [(els[i][0], cache[hwm._el_key(els[i])]) for i in keep]


SWAP16 = np.eye(16)[[4 * (i % 4) + i // 4 for i in range(16)]]


def fuse(ops, absorb, merge=False):
    out, pend, last = [], {}, {}
    for qs, R in ops:
        if len(qs) == 1:
            q = qs[0]
            pend[q] = R @ pend[q] if q in pend else R
            continue
        a, b = qs
        if absorb:
            Ra, Rb = pend.pop(a, np.eye(4)), pend.pop(b, np.eye(4))
            R = R @ np.kron(Rb, Ra)
        else:
            for q in qs:
                if q in pend:
                    out.append(((q,), pend.pop(q)))
                    last[q] = len(out) - 1
        j = last.get(a)
        if merge and j is not None and j == last.get(b) and set(out[j][0]) == {a, b}:
            Rp = out[j][1] if out[j][0] == qs else SWAP16 @ out[j][1] @ SWAP16
            R = R @ Rp
            R[np.abs(R) < 1e-14] = 0.0
            out[j] = (qs, R)
            continue
        R = R.copy()
        R[np.abs(R) < 1e-14] = 0.0
        out.append((qs, R))
        last[a] = last[b] = len(out) - 1
    for q, R in pend.items():
        out.append(((q,), R))
    return out


def run(jl, ops, n, s, eps):
    qinds = [[q + 1 for q in qs] for qs, _ in ops]
    rows = [[[(int(j), float(R[a, j])) for j in np.nonzero(R[a])[0]] for a in range(R.shape[0])] for _, R in ops]
    if os.environ.get("ENGINE", "2") == "2":
        cf = jl._hw_build_f2(qinds, rows, n)
        t0 = time.perf_counter()
        v, m = jl._hw_expect_f2(cf, n, [q + 1 for q in s], eps)
        return float(v), int(m), time.perf_counter() - t0
    cf = jl._hw_build_f(qinds, rows)
    t0 = time.perf_counter()
    v, m = jl._hw_expect_f(cf, n, [q + 1 for q in s], eps)
    return float(v), int(m), time.perf_counter() - t0


def setup(reg, c, circ):
    els = hwm.elements(circ, reg, c)
    p0 = hwm.nominal(reg)
    cache = {}
    for el in els:
        k = hwm._el_key(el)
        if k not in cache:
            cache[k] = hwm._channel_ptm(*hwm.channel(el, c, p0))
    return els, cache
