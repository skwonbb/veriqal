"""Promised region and violations on the coupling map (Sec. III-A).
Usage: python src/fig_regions.py <out.png>
"""
import csv
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

H = "data/calibration"
DEV = {"boston": f"{H}/ibm_boston_20261027_2040", "fez": f"{H}/ibm_fez_20261027_2256"}
META = "data/circuits/n8/qml_L2_c0/meta.json"
NORM = LogNorm(1e-3, 5e-2, clip=True)
CMAP = plt.get_cmap("YlOrRd")
DEG = 4.0


def load(base):
    ro = {int(r["qubit"]): float(r["readout_error"]) for r in csv.DictReader(open(f"{base}_qubits.csv"))}
    cz = {tuple(sorted((int(r["q0"]), int(r["q1"])))): float(r["cz_error"]) for r in csv.DictReader(open(f"{base}_edges.csv"))}
    return ro, cz


def coords(E):
    pos = {}
    for a, b in E:
        for q in (a, b):
            if q % 20 < 16:
                pos[q] = (q % 20, -2 * (q // 20))
    for a, b in E:
        for q, p in ((a, b), (b, a)):
            if q % 20 >= 16 and p % 20 < 16 and p // 20 == q // 20:
                pos[q] = (p % 20, -2 * (q // 20) - 1)
    return pos


def draw(ax, ro, cz, region, scale=1.0):
    pos = coords(cz)
    s = set(region)
    for (a, b), v in cz.items():
        f = scale if a in s and b in s else 1.0
        if a in s and b in s:
            ax.plot(*zip(pos[a], pos[b]), color="black", lw=4.6, zorder=4, solid_capstyle="round")
            ax.plot(*zip(pos[a], pos[b]), color=CMAP(NORM(f * v)), lw=2.6, zorder=5, solid_capstyle="round")
        else:
            ax.plot(*zip(pos[a], pos[b]), color="#9A9A9A", lw=2.4, zorder=0, solid_capstyle="round")
            ax.plot(*zip(pos[a], pos[b]), color=CMAP(NORM(v)), lw=1.4, zorder=1, solid_capstyle="round")
    for q, v in ro.items():
        f = scale if q in s else 1.0
        if q in s:
            ax.scatter(*pos[q], s=26, color=CMAP(NORM(f * v)), zorder=6, edgecolors="black", linewidths=1.0)
        else:
            ax.scatter(*pos[q], s=9, color=CMAP(NORM(v)), zorder=2, edgecolors="#9A9A9A", linewidths=0.4)
    ax.set_aspect("equal")
    ax.axis("off")


m = json.load(open(META))["targets"]
bo, fz = load(DEV["boston"]), load(DEV["fez"])
plt.rcParams.update({"font.size": 7})
fig, axs = plt.subplots(1, 4, figsize=(7.16, 1.6))
draw(axs[0], *bo, m["promise"]["qubits"])
draw(axs[1], *bo, m["B3"]["qubits"])
draw(axs[2], *bo, m["promise"]["qubits"], scale=DEG)
draw(axs[3], *fz, m["A2"]["qubits"])
for ax, t in zip(axs, ["(a) Promised (ibm_boston)", "(b) Reloc (ibm_boston)",
                       "(c) Degrade (ibm_boston)", "(d) Swap (ibm_fez)"]):
    ax.text(0.5, -0.09, t, transform=ax.transAxes, ha="center", va="top", fontsize=6)
    ax.add_patch(plt.Rectangle((-0.03, -0.05), 1.06, 1.09, transform=ax.transAxes, fill=False,
                               lw=0.6, ec="#555555", clip_on=False))
cax = fig.add_axes([0.905, 0.19, 0.011, 0.74])
cb = fig.colorbar(plt.cm.ScalarMappable(NORM, CMAP), cax=cax, orientation="vertical", ticks=[1e-3, 1e-2, 5e-2])
cb.ax.set_yticklabels([r"$10^{-3}$", r"$10^{-2}$", r"$5\times10^{-2}$"])
cb.ax.minorticks_off()
cb.set_label("Error rate", labelpad=2, fontsize=6)
cb.ax.tick_params(labelsize=5.5, pad=1)
fig.subplots_adjust(left=0.015, right=0.885, bottom=0.2, top=0.95, wspace=0.13)
fig.savefig(sys.argv[1], dpi=300)
