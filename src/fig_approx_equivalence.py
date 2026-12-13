"""Exact vs approximate detector (Sec. VI-D).
Usage: python src/fig_approx_equivalence.py <out.png>
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import tables_8q as T

S = T.load("s3b")
X = range(len(T.SHOTS))
TITLE = {"A1": r"Swap$_{\rm I}$", "A2": r"Swap$_{\rm II}$", "A3": r"Swap$_{\rm III}$",
         "B2": r"Reloc$_{\rm avg}$", "B3": r"Reloc$_{\rm w}$", "C3": r"Degrade$_{\times 1.3}$"}
EXACT, APPROX = "#333333", "#E84A00"
BAND_FAM, BAND_L, DELTA = "#4292C6", "#6A51A3", "#000000"
W, LEFT, RIGHT, PW, GAP, PH, BOTTOM, TOP, HS = 7.16, 0.357, 7.118, 1.035, 0.110, 0.832, 0.44, 0.30, 0.12


def rate(sc, method, cells=T.CELLS):
    return [T.pct(*T.count(S, cells, n, sc, method, "JM")) for n in T.SHOTS]


FAM = [[(f, L) for L in T.LS] for f in T.FAMS]
DEP = [[(f, L) for f in T.FAMS] for L in T.LS]


def band(rows):
    return [min(v) for v in zip(*rows)], [max(v) for v in zip(*rows)]


def diff(sc, cells):
    return [y - x for x, y in zip(rate(sc, "exact", cells), rate(sc, "approx", cells))]


def draw(out):
    plt.rcParams.update({"font.size": 7})
    h = BOTTOM + 2 * PH + PH * HS + TOP
    fig = plt.figure(figsize=(W, h))
    gs = fig.add_gridspec(2, 6, left=LEFT / W, right=RIGHT / W, bottom=BOTTOM / h, top=1 - TOP / h,
                          wspace=GAP / PW, hspace=HS)
    first = {}
    for k, sc in enumerate(T.SC):
        ax = fig.add_subplot(gs[0, k], sharey=first.get(0))
        first.setdefault(0, ax)
        for m, c, ls, mk, mfc, name in [("exact", EXACT, "-", "o", EXACT, "Exact"),
                                        ("approx", APPROX, "--", "s", "none", "Approximate")]:
            lo, hi = band([rate(sc, m, g) for g in FAM])
            if m == "exact":
                ax.fill_between(X, lo, hi, color=c, alpha=0.15, lw=0)
            else:
                ax.plot(X, lo, ":", color=c, lw=0.8)
                ax.plot(X, hi, ":", color=c, lw=0.8)
            ax.plot(X, rate(sc, m), ls, marker=mk, color=c, lw=0.75, ms=2.5, mfc=mfc, mew=0.8, label=name)
        ax.set_ylim(0, 105)
        ax.set_yticks([0, 25, 50, 75, 100])
        if k == 0:
            ax.set_ylabel("Detection (%)", labelpad=1)
        ax = fig.add_subplot(gs[1, k], sharey=first.get(1))
        first.setdefault(1, ax)
        for groups, c, name in [(FAM, BAND_FAM, "range over families"), (DEP, BAND_L, r"range over $L$")]:
            ax.fill_between(X, *band([diff(sc, g) for g in groups]), color=c, alpha=0.25, lw=0, label=name)
        ax.plot(X, diff(sc, T.CELLS), "-", marker="s", color=DELTA, lw=0.75, ms=2.0, label=r"$\Delta$")
        ax.axhline(0, color="0.5", lw=0.6)
        ax.set_ylim(-3.5, 3.5)
        ax.set_yticks([-3, 0, 3])
        if k == 0:
            ax.set_ylabel(r"$\Delta$ (%p)", labelpad=1)
    hs = first[0].get_legend_handles_labels()[0] + first[1].get_legend_handles_labels()[0]
    fig.legend(hs, [x.get_label() for x in hs], loc="upper center", ncol=5, fontsize=6.5, frameon=False,
               handlelength=2.5, bbox_to_anchor=(0.5, 1.0))
    for ax in fig.axes:
        ss = ax.get_subplotspec()
        ax.set_xlim(-0.3, len(T.SHOTS) - 0.7)
        ax.set_xticks(X, ["1k", "2k", "5k", "10k", "20k", "50k"])
        ax.tick_params(labelsize=6, pad=1.5, labelleft=ss.colspan.start == 0, labelbottom=ss.rowspan.start == 1)
        ax.grid(alpha=0.3)
        if ss.rowspan.start == 1:
            k = ss.colspan.start
            ax.set_xlabel(f"N\n({'abcdef'[k]}) {TITLE[T.SC[k]]}", labelpad=1)
    fig.savefig(out, dpi=300)


if __name__ == "__main__":
    draw(sys.argv[1])
