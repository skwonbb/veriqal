"""Time and memory against eps (Sec. VI-G).
Usage: python src/tables_eps_cost.py <out.md>
"""
import json
import os
import sys

import numpy as np

D = "data/sim"
EPS = {"f": ["1e-5", "1e-4", "1e-3"], "D": ["1e-5", "1e-4", "1e-3"], "cov": ["1e-3", "1e-2", "1e-1"]}
MAIN = {"f": "1e-5", "D": "1e-4", "cov": "1e-3"}
SUP = {"1e-5": "10⁻⁵", "1e-4": "10⁻⁴", "1e-3": "10⁻³", "1e-2": "10⁻²", "1e-1": "10⁻¹"}


def runs(n, L, step, eps):
    out = []
    for c in range(5):
        p = (f"{D}/cost/n{n}_L{L}_c{c}_approx.json" if eps == MAIN[step]
             else f"{D}/cost_eps/n{n}_L{L}_c{c}_{step}_e{eps}.json")
        if os.path.exists(p):
            out.append(json.load(open(p)))
    return out


def alone(n, L, step, eps):
    out = []
    for c in range(5):
        p = f"{D}/cost_eps/n{n}_L{L}_c{c}_{step}_e{eps}.json"
        if os.path.exists(p):
            out.append(json.load(open(p)))
    return out


def mem(n, L, step, eps, js):
    if step == "D":
        return [max(s["peak_gb"] for s in j["stats"] if "peak_gb" in s) for j in js]
    return [j["peak_total_gb"] for j in alone(n, L, step, eps)]


def cell(v, fmt):
    v = [x for x in v if x is not None]
    return "" if not v else fmt(np.mean(v))


def main(path):
    out = []
    for step, name in (("f", "(a) prediction f"), ("D", "(b) sensitivity D"), ("cov", "(c) shot-noise covariance")):
        cols = [(e, L) for e in EPS[step] for L in (2, 4, 6)]
        out.append(f"\n**{name}.**\n")
        out.append("| ε | " + " | ".join(SUP[e] + (" (main)" if e == MAIN[step] else "") for e, _ in cols) + " |")
        out.append("|---|" + "---|" * len(cols))
        out.append("| **L** | " + " | ".join(str(L) for _, L in cols) + " |")
        for what in ("time (s)", "memory (GB)"):
            for n in (8, 50, 100):
                row = []
                for e, L in cols:
                    js = runs(n, L, step, e)
                    if not js:
                        row.append("×")
                    elif what.startswith("time"):
                        row.append(cell([j["time"][step] for j in js], lambda x: f"{x:,.0f}"))
                    else:
                        row.append(cell(mem(n, L, step, e, js), lambda x: f"{x:.1f}"))
                out.append(f"| {n} qubits, {what} | " + " | ".join(row) + " |")
    open(path, "w", encoding="utf-8").write("\n".join(out) + "\n")


if __name__ == "__main__":
    main(sys.argv[1])
