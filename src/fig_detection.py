"""Detection rate per circuit family and per depth (Sec. VI-B).
Usage: python src/fig_detection.py <out.png>
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import tables_8q as T

R = T.load("s3b")
X = range(len(T.SHOTS))
FCOL = {"qml_linear": "#6BAED6", "qml": "#08519C", "random_linear": "#FD8D3C", "random": "#A63603"}
FMK = {"qml_linear": "o", "qml": "s", "random_linear": "^", "random": "D"}
LCOL = {2: "#9E9AC8", 4: "#6A51A3", 6: "#3F007D"}
LMK = {2: "o", 4: "s", 6: "^"}
TITLE = {"A1": r"Swap$_{\rm I}$", "A2": r"Swap$_{\rm II}$", "A3": r"Swap$_{\rm III}$",
         "B2": r"Reloc$_{\rm avg}$", "B3": r"Reloc$_{\rm w}$", "C3": r"Degrade$_{\times 1.3}$"}
W, H = 7.16, 2.9


def rate(cells, n, sc):
    return T.pct(*T.count(R, cells, n, sc, "approx", "JM"))


def row(axs, groups, col, mk, off):
    for k, (ax, sc) in enumerate(zip(axs, T.SC)):
        for g, cells, split in groups:
            per = [[rate([c], n, sc) for n in T.SHOTS] for c in split]
            y = [rate(cells, n, sc) for n in T.SHOTS]
            ax.fill_between(X, [min(v) for v in zip(*per)], [max(v) for v in zip(*per)], color=col[g], alpha=0.10, lw=0)
            ax.plot(X, y, "-", marker=mk[g], color=col[g], lw=0.75, ms=2.0)
        ax.set_xticks(X, ["1k", "2k", "5k", "10k", "20k", "50k"])
        ax.set_xlim(-0.3, len(T.SHOTS) - 0.7)
        ax.tick_params(labelsize=6, pad=1.5)
        ax.set_ylim(0, 102)
        ax.set_yticks([0, 25, 50, 75, 100], ["0", "25", "50", "75", "100"])
        ax.grid(alpha=0.3)
        ax.set_xlabel(f"N\n({'abcdefghijkl'[off + k]}) {TITLE[sc]}", labelpad=1)
    axs[0].set_ylabel("detection rate (%)", labelpad=1)


def main(out):
    plt.rcParams.update({"font.size": 7})
    fig, axs = plt.subplots(2, 6, figsize=(W, H), sharey=True)
    fams = [(f, [(f, L) for L in T.LS], [(f, L) for L in T.LS]) for f in T.FAMS]
    depths = [(L, [(f, L) for f in T.FAMS], [(f, L) for f in T.FAMS]) for L in T.LS]
    row(axs[0], fams, FCOL, FMK, 0)
    row(axs[1], depths, LCOL, LMK, 6)
    h = [plt.Line2D([], [], color=FCOL[f], marker=FMK[f], ms=2.0, lw=0.75) for f in T.FAMS]
    h += [plt.Line2D([], [], color=LCOL[L], marker=LMK[L], ms=2.0, lw=0.75) for L in T.LS]
    lab = [T.FNAME[f] for f in T.FAMS] + [f"L = {L}" for L in T.LS]
    fig.legend(h, lab, loc="upper center", ncol=7, frameon=False, columnspacing=1.2, handlelength=1.8)
    fig.subplots_adjust(left=0.357 / W, right=7.118 / W, bottom=0.44 / H, top=1 - 0.25 / H,
                        wspace=0.110 / 1.035, hspace=0.62)
    fig.savefig(out, dpi=300)


if __name__ == "__main__":
    main(sys.argv[1])
