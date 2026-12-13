"""Error of f or D at other eps against the exact values (Sec. VI-D).
Usage: python src/main_s3b_eps.py <cdir> <exact prefix> <approx prefix> <out.json> [f|D]
"""
import json
import sys

import numpy as np

import hwm
import main_sim as M
from main_s3b import raw_at

EPS = {"f": (1e-5, 1e-4, 1e-3), "D": (1e-5, 1e-4, 1e-3)}
MAIN = {"f": (1e-5, "f_main"), "D": (1e-4, "D_main")}

if __name__ == "__main__":
    cdir, s1, s3b, out = sys.argv[1:5]
    which = sys.argv[5] if len(sys.argv) > 5 else "f"
    meta, reg, c, circs = M.load(cdir)
    ca = M.allow(c, 0.0)
    circ = circs["promise"]
    z = np.load(f"{s1}_probs.npz")
    fe = z["f"]
    ref = json.load(open(f"{s3b}.json"))["accuracy"][MAIN[which][1]]
    res = {"cdir": cdir}
    for eps in EPS[which]:
        if which == "f":
            d = np.abs(hwm.readout_apply(raw_at(circ, reg, ca, hwm.nominal(reg), eps), reg, ca) - fe)
        else:
            d = np.abs(hwm.pauli_fD(circ, reg, ca, M.EPS_F, eps_grad=eps)[1] - z["D"])
        e = d if which == "f" else d.sum(axis=0)
        res[f"{eps:.0e}"] = {"max": float(d.max()), "median": float(np.median(d)),
                             **{f"{'shot' if which == 'f' else 'sum_shot'}_{N}":
                                float((e / np.sqrt((1 - fe ** 2) / N)).max()) for N in (10000, 50000)}}
    k = f"{MAIN[which][0]:.0e}"
    assert np.isclose(res[k]["max"], ref, rtol=1e-6, atol=1e-12), (res[k]["max"], ref)
    json.dump(res, open(out, "w"))
    print(json.dumps(res), flush=True)
