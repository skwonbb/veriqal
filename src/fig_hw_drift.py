"""sigma_m of the compliant hardware runs in run order (Sec. VI-E).
Usage: python src/fig_hw_drift.py <out.png>
"""
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from hw_score import first_pass

COL = {2: "#9E9AC8", 4: "#6A51A3", 6: "#3F007D"}
MK = {2: "o", 4: "s", 6: "^"}
X = np.arange(1, 11)


def need(n, L):
    z = np.load(f"data/hw/scores/n{n}_L{L}_approx.npz")
    info = json.loads(str(z["info"]))
    S, thr, sig = z["score"], z["thr"], np.append(z["sig"], np.nan)
    v = np.full((5, 10), np.nan)
    for j, d in enumerate(info):
        if d["run"] == "compliant":
            v[d["circuit"], d["rep"]] = 100 * sig[first_pass(S[j, 0], thr[j])]
    return v


plt.rcParams.update({"font.size": 7})
fig, axs = plt.subplots(1, 3, figsize=(3.5, 1.55), sharey=True)
for k, (ax, n) in enumerate(zip(axs, (8, 50, 100))):
    for L in (2, 4, 6):
        v = need(n, L)
        ax.plot(X, np.median(v, 0), "-", marker=MK[L], color=COL[L], lw=0.75, ms=2.0)
    ax.set_xticks([2, 4, 6, 8, 10])
    ax.set_xlim(0.5, 10.5)
    ax.set_ylim(0, 3.5)
    ax.set_yticks([0, 1, 2, 3])
    ax.tick_params(labelsize=6, pad=1.5)
    ax.grid(alpha=0.3)
    ax.set_xlabel(f"# of runs\n({'abc'[k]}) {n} qubits", labelpad=1)
axs[0].set_ylabel(r"$\sigma_m$ (%)", labelpad=1)
h = [plt.Line2D([], [], color=COL[L], marker=MK[L], ms=2.0, lw=0.75) for L in (2, 4, 6)]
fig.legend(h, [f"L = {L}" for L in (2, 4, 6)], loc="upper center", ncol=3, frameon=False)
fig.subplots_adjust(left=0.13, right=0.98, bottom=0.34, top=0.84, wspace=0.08)
fig.savefig(sys.argv[1], dpi=300, bbox_inches="tight", pad_inches=0.01)
