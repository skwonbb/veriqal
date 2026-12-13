import numpy as np

import hwm
from hwm import _channel_ptm

try:
    import torch
    DEV = "cuda" if torch.cuda.is_available() else "cpu"
except ImportError:
    torch = None


def _t(x):
    return torch.as_tensor(np.asarray(x), dtype=torch.float64, device=DEV)


PAULI = np.array([np.eye(2), [[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])
P2 = np.array([np.kron(PAULI[b], PAULI[a]) for b in range(4) for a in range(4)])


def relax(t, T1, T2, sT):
    e1, e2 = torch.exp(-t * sT / T1), torch.exp(-t * sT / T2)
    R = torch.zeros(len(sT), 4, 4, dtype=torch.float64, device=DEV)
    R[:, 0, 0] = 1
    R[:, 1, 1] = R[:, 2, 2] = e2
    R[:, 3, 0] = 1 - e1
    R[:, 3, 3] = e1
    return R


def depol(lam, d):
    lam = torch.clamp(lam, max=1.0)
    R = torch.diag_embed((1 - lam)[:, None].expand(-1, d * d).clone())
    R[:, 0, 0] = 1
    return R


def kron(A, B):
    return torch.einsum("bij,bkl->bikjl", A, B).reshape(A.shape[0], A.shape[1] * B.shape[1], A.shape[2] * B.shape[2])


def zz_ptm(a):
    ph = torch.exp(-1j * a.to(torch.complex128))
    U = torch.zeros(len(a), 4, 4, dtype=torch.complex128, device=DEV)
    U[:, 0, 0] = U[:, 1, 1] = U[:, 2, 2] = 1
    U[:, 3, 3] = ph
    P = torch.as_tensor(P2, dtype=torch.complex128, device=DEV)
    return torch.einsum("pij,bjk,qkl,bil->bpq", P, U, P, U.conj()).real / 4


def element_ptms(els, c, S):
    B = S.shape[0]
    out = []
    fixed = {}
    for el in els:
        qs, kind, info, deps = el
        if kind in ("u", "g1", "cz"):
            key = hwm._el_key(el)
            if key not in fixed:
                U = info["mat"] if kind != "cz" else info.get("mat", np.diag([1, 1, 1, -1]))
                fixed[key] = _t(_channel_ptm(U, None))
            RU = fixed[key]
        if kind == "u":
            out.append((qs, RU))
        elif kind == "init":
            p = torch.clamp(c["init"][qs[0]] * S[:, deps[0]], max=0.5)
            R = torch.zeros(B, 4, 4, dtype=torch.float64, device=DEV)
            R[:, 0, 0] = R[:, 1, 1] = 1
            R[:, 2, 2] = R[:, 3, 3] = 1 - 2 * p
            out.append((qs, R))
        elif kind == "g1":
            q = qs[0]
            e = (c["e1"] if info["name"] == "sx" else c["ex"])[q]
            R = relax(info["t"], c["T1"][q], c["T2"][q], S[:, deps[1]]) @ depol(2 * e * S[:, deps[0]], 2) @ RU
            out.append((qs, R))
        elif kind == "cz":
            e = c["e2"][info["e"]]
            Rr = kron(relax(info["t"], c["T1"][qs[1]], c["T2"][qs[1]], S[:, deps[2]]),
                      relax(info["t"], c["T1"][qs[0]], c["T2"][qs[0]], S[:, deps[1]]))
            out.append((qs, Rr @ depol(4 / 3 * e * S[:, deps[0]], 4) @ RU))
        elif kind == "idle":
            q = qs[0]
            out.append((qs, relax(info["t"], c["T1"][q], c["T2"][q], S[:, deps[0]])))
        elif kind == "zz":
            out.append((qs, zz_ptm(2 * np.pi * c["zz"][info["e"]] * S[:, deps[0]] * info["t"])))
    return out


L = "abcdefghijklmnopqrstuvwxyz"


def evolve(ops, n, B):
    v = _t([1.0, 0.0, 0.0, 1.0])
    z = v
    for _ in range(n - 1):
        z = torch.einsum("...i,j->...ij", z, v)
    r = z.expand((B,) + (4,) * n).clone()
    ax = L[1:n + 1]
    for qs, R in ops:
        bz = "z" if R.dim() == 3 else ""
        if len(qs) == 1:
            q = qs[0]
            o = ax[:q] + "Y" + ax[q + 1:]
            r = torch.einsum(bz + "Y" + ax[q] + ",z" + ax + "->z" + o, R, r)
        else:
            a, b = qs
            Rr = R.reshape(R.shape[:-2] + (4, 4, 4, 4))
            o = "".join("X" if i == a else "Y" if i == b else ax[i] for i in range(n))
            r = torch.einsum(bz + "YX" + ax[b] + ax[a] + ",z" + ax + "->z" + o, Rr, r)
    return r


def probs(circ, reg, c, S, R_scale):
    S, R_scale = _t(S), _t(R_scale)
    B, n = S.shape[0], reg.n
    sub = evolve(element_ptms(hwm.elements(circ, reg, c), c, S), n, B)
    iz = torch.as_tensor([0, 3], device=DEV)
    for q in range(n):
        sub = torch.index_select(sub, 1 + q, iz)
    e = torch.clamp(_t(c["ro"]) * R_scale, max=0.5)
    a, b = _t(c["ra"]) * e, _t(c["rb"]) * e
    al, be = 1 - a - b, b - a
    ax = L[1:n + 1]
    H = _t([[0.5, 0.5], [0.5, -0.5]])
    for q in range(n):
        M = torch.zeros(B, 2, 2, dtype=torch.float64, device=DEV)
        M[:, 0, 0] = 1
        M[:, 1, 0] = be[:, q]
        M[:, 1, 1] = al[:, q]
        o = ax[:q] + "Y" + ax[q + 1:]
        sub = torch.einsum("zY" + ax[q] + ",z" + ax + "->z" + o, M, sub)
        sub = torch.einsum("Y" + ax[q] + ",z" + ax + "->z" + o, H, sub)
    p = torch.clamp(sub.permute(0, *range(n, 0, -1)).reshape(B, 2 ** n), min=0)
    return (p / p.sum(1, keepdim=True)).cpu().numpy()
