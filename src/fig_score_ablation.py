"""Score ablation, detection rate averaged over the six violations (Sec. VI-C).
Usage: python src/fig_score_ablation.py <out.png>
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import tables_8q as T

S = T.load_a()
X = range(len(T.SHOTS))
GROUPS = [("(a) F and a per-statistic check",
           [("F (ours)", "main", "J", "k", "o", 1.4), ("PSC", "range_check", "flag", "#1f5fbf", "s", 0.75)], (86.5, 92)),
          ("(b) A and four alternative scorers",
           [("A (ours)", "main", "M", "k", "o", 1.4), ("OCSVM", "ocsvm", "flag", "#1a9a6a", "^", 0.75),
            ("IF", "iforest", "flag", "#c8287a", "D", 0.75), ("LR", "logistic", "flag", "#e0601a", "s", 0.75),
            ("MLP", "mlp", "flag", "#7040b0", "v", 0.75)], (89.3, 91.6))]


def avg(method, key):
    return [sum(T.pct(*T.count(S, T.CELLS, n, sc, method, key)) for sc in T.SC) / len(T.SC) for n in T.SHOTS]


def draw(ax, rows, ms):
    for name, method, key, c, mk, lw in reversed(rows):
        ax.plot(X, avg(method, key), color=c, marker=mk, lw=lw, ms=ms, label=name, zorder=3 if c == "k" else 2)


def main(out):
    plt.rcParams.update({"font.size": 7, "font.family": "DejaVu Sans"})
    fig, axs = plt.subplots(1, 2, figsize=(3.5, 1.6))
    for i, (ax, (title, rows, ylim)) in enumerate(zip(axs, GROUPS)):
        draw(ax, rows, 2.0)
        ax.set_xticks(X, [T.NL[n] for n in T.SHOTS])
        ax.set_ylim(20, 100)
        ax.set_xlabel("N\n" + title, linespacing=1.35)
        if i == 0:
            ax.set_ylabel("detection rate (%)")
        ax.grid(alpha=0.3)
        h, l = ax.get_legend_handles_labels()
        ax.legend(h[::-1], l[::-1], fontsize=5.5, loc="upper left", frameon=False, ncol=1 if i == 0 else 2,
                  handlelength=1.2, columnspacing=0.6, labelspacing=0.25, borderaxespad=0.2)
        ins = ax.inset_axes([0.68, 0.17, 0.28, 0.25])
        draw(ins, rows, 2.0)
        ins.set_xlim(4.9, 5.1)
        ins.set_ylim(*ylim)
        ins.set_xticks([5], ["50k"])
        ins.tick_params(labelsize=5, pad=1)
        ins.grid(alpha=0.3)
        ax.indicate_inset_zoom(ins, edgecolor="0.4")
    fig.tight_layout(pad=0.3, w_pad=0.8)
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.01)


if __name__ == "__main__":
    main(sys.argv[1])
