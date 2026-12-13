"""sigma_m against the public items (Sec. VI-F).
Usage: python src/fig_hw_items.py <out.png>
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
NAMES = ["1Q gate", "+2Q gate", "+Readout", "+RO asym.", "+T1, T2", "+Static ZZ", "+Init."]
X = np.arange(1, 8)


def stages(L):
    z = np.load(f"data/hw/items/n8_L{L}.npz")
    S, thr, sig = z["score"], z["thr"], np.append(z["sig"], np.nan)
    c = np.array([d["circuit"] for d in json.loads(str(z["info"]))])
    out = []
    for k in range(len(X)):
        need = np.array([100 * sig[first_pass(S[k, x], thr[k, x])] for x in range(S.shape[1])])
        gap = S[k, :, 0] / thr[k, :, 0]
        out.append([np.median(need), np.median(gap)]
                   + [f([np.median(v[c == i]) for i in set(c)]) for v in (need, gap) for f in (min, max)])
    return np.array(out).T


plt.rcParams.update({"font.size": 7})
fig, axs = plt.subplots(1, 2, figsize=(3.5, 1.75))
V = {L: stages(L) for L in (2, 4, 6)}
for j, ax in enumerate(axs):
    Y = np.array([V[L][j] for L in (2, 4, 6)])
    ax.fill_between(X, Y.min(0), Y.max(0), color="#6A51A3", alpha=0.10, lw=0)
    for L in (2, 4, 6):
        ax.plot(X, V[L][j], "-", marker=MK[L], color=COL[L], lw=0.75, ms=2.0)
axs[0].set_ylim(1.2, 2.2)
axs[0].set_yticks([1.2, 1.4, 1.6, 1.8, 2.0, 2.2])
axs[1].set_ylim(0, 25)
for k, ax in enumerate(axs):
    ax.grid(alpha=0.3)
    ax.tick_params(labelsize=6, pad=1.5)
    ax.set_xticks(X)
    ax.set_xticklabels(NAMES, fontsize=5.5, rotation=60, ha="right", rotation_mode="anchor")
    ax.set_xlabel(f"({'ab'[k]}) " + [r"$\sigma_m$ (%)", r"Score / threshold at $\sigma_m = 0$"][k], labelpad=1)
h = [plt.Line2D([], [], color=COL[L], marker=MK[L], ms=2.0, lw=0.75) for L in (2, 4, 6)]
fig.legend(h, [f"L = {L}" for L in (2, 4, 6)], loc="upper center", ncol=3, frameon=False)
fig.subplots_adjust(left=0.08, right=0.98, bottom=0.36, top=0.86, wspace=0.25)
fig.savefig(sys.argv[1], dpi=300)
