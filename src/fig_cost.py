"""User cost (Sec. VI-G).
Usage: python src/fig_cost.py <out.png>
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np

import tables_cost as T

NS, LS = (8, 50, 100), (2, 4, 6)
QSTY = {8: ("#E78AC3", "-", "o"), 50: ("#CE1256", "-", "s"), 100: ("#67001F", "-", "^")}
PARTS = [("f", r"Prediction $f(\mathbf{1})$", "#C7E9B4"), ("D", "Sensitivity $D$", "#7FCDBB"),
         ("cov", r"Covariance $\Sigma$", "#1D91C0"),
         ("cal", "Scoring", "#253494")]


def lines(ax, key, rng):
    for n in NS:
        c, ls, mk = QSTY[n]
        v = np.array([[key(d) for d in T.load(n, L)] for L in LS])
        ax.fill_between(LS, v.min(1), v.max(1), color=c, alpha=0.10, lw=0)
        ax.plot(LS, v.mean(1), color=c, ls=ls, marker=mk, ms=2.0, lw=0.75, label=f"{n} qubits")
        for i, L in enumerate(LS):
            ax.scatter(L + rng.uniform(-0.12, 0.12, 5), v[i], s=4, color=c, alpha=0.7, lw=0, zorder=3)
    ax.set_xticks(LS, [str(L) for L in LS])
    ax.set_xlim(1.6, 6.4)
    ax.grid(alpha=0.3)


if __name__ == "__main__":
    plt.rcParams.update({"font.size": 7})
    fig = plt.figure(figsize=(7.16, 1.85))
    W, H, B, PH = 7.16, 1.85, 0.5, 0.98
    X = [(0.5, 1.2), (2.2, 1.2), (4.05, 0.78), (5.17, 0.78), (6.29, 0.78)]
    axs = [fig.add_axes((x / W, B / H, w / W, PH / H)) for x, w in X]
    rng = np.random.default_rng(0)
    lines(axs[0], lambda d: d["time_total"] / 3600, rng)
    axs[0].set_yscale("log")
    axs[0].yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    axs[0].set_ylabel("Time per circuit (h)")
    lines(axs[1], lambda d: d["peak_total_gb"], rng)
    axs[1].axhline(32, color="#888888", lw=0.8, ls="--")
    axs[1].text(1.65, 28.5, "Desktop RAM", color="#888888", fontsize=6)
    axs[1].set_ylim(0, 35)
    axs[1].set_ylabel("Peak memory (GB)")
    for ax, n in zip(axs[2:], NS):
        ds = [T.load(n, L) for L in LS]
        tot = np.array([np.mean([d["time_total"] for d in r]) for r in ds])
        b = np.zeros(len(LS))
        for k, name, c in PARTS:
            v = np.array([np.mean([d["time"][k] for d in r]) for r in ds]) / tot * 100
            ax.bar(range(len(LS)), v, 0.7, bottom=b, color=c, edgecolor="white", lw=0.4, label=name)
            b += v
        ax.set_xticks(range(len(LS)), [str(L) for L in LS])
        ax.set_ylim(0, 100)
        ax.grid(alpha=0.3, axis="y")
        ax.set_axisbelow(True)
        if n == 8:
            ax.set_ylabel("Share of time (%)")
    for ax, t, name in zip(axs, "abcde", ["Total time", "Peak memory"] + [f"{n} qubits" for n in NS]):
        ax.set_xlabel(f"L\n({t}) {name}", labelpad=1)
    fig.canvas.draw()
    for group, ncol, hl in [(axs[:2], 3, 2.2), (axs[2:], 4, 1)]:
        x0, x1 = group[0].get_position().x0, group[-1].get_position().x1
        h, lab = group[0].get_legend_handles_labels()
        fig.legend(h, lab, ncol=ncol, frameon=False, loc="lower center", bbox_to_anchor=((x0 + x1) / 2, group[0].get_position().y1 + 0.01),
                   fontsize=6, handlelength=hl, columnspacing=1.0)
    fig.savefig(sys.argv[1], dpi=300, bbox_inches="tight", pad_inches=0.01)
