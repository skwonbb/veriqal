"""Tables of the 8-qubit evaluation, exact and approximate detectors (Sec. VI-D).
Usage: python src/tables_8q.py <out.md>
"""
import glob
import json
import os
import sys

D = "data/sim/n8"
FAMS = ["qml_linear", "qml", "random_linear", "random"]
FNAME = {"qml_linear": "QML-linear", "qml": "QML-pairwise", "random_linear": "Random-linear", "random": "Random-pairwise"}
LS = [2, 4, 6]
SHOTS = ["1000", "2000", "5000", "10000", "20000", "50000"]
NL = {"1000": "1k", "2000": "2k", "5000": "5k", "10000": "10k", "20000": "20k", "50000": "50k"}
SC = ["A1", "A2", "A3", "B2", "B3", "C3"]
NAME = {"A1": "Swap_I", "A2": "Swap_II", "A3": "Swap_III", "B2": "Reloc_avg", "B3": "Reloc_w", "C3": "Degrade_×1.3"}
HEAD = " | ".join(NAME[x] for x in SC)
CELLS = [(f, L) for f in FAMS for L in LS]
DA = "data/sim/n8_design_approx"
DE = "data/sim/n8_eps_f"
DED = "data/sim/n8_eps_D"
DEA = "data/sim/n8_eps_fD_rates"
DEC = "data/sim/n8_eps_cov"
DEC1 = "data/sim/n8_eps_cov_1e-1"


def load(kind):
    out = {}
    for f in glob.glob(f"{D}/*/{kind}_t0.0.json"):
        circ = os.path.basename(os.path.dirname(f))
        out[(circ.rsplit("_L", 1)[0], int(circ.rsplit("_L", 1)[1][0]), int(circ[-1]))] = json.load(open(f))
    return out


def load_a(suffix=""):
    out = {}
    for f in glob.glob(f"{DA}/*_t0.0{suffix}.json"):
        circ = os.path.basename(f)[:-len(f"_t0.0{suffix}.json")]
        out[(circ.rsplit("_L", 1)[0], int(circ.rsplit("_L", 1)[1][0]), int(circ[-1]))] = json.load(open(f))
    return out


def count(R, cells, N, sc, method, key):
    a = n = 0
    for fam, L in cells:
        for c in range(5):
            r = R[(fam, L, c)]["shots"][N]
            s = (r[method] if method else r)[sc]
            a += s[key]
            n += s["n"]
    return a, n


def pct(a, n):
    return 100.0 * a / n


def fmt(a, n):
    p = pct(a, n)
    ps = f"{p:.0f}" if a in (0, n) else f"{p:.2f}" if p < 10 or p > 99.9 else f"{p:.1f}"
    return f"{a:,}/{n:,} ({ps}%)"


BETTER = [("half", "all halved (s = 0.5)"), ("rand", "random (s ~ U(0, 1))"), ("edge", "some 0, rest published (s in {0, 1})")]


def better_table(R, B, m=None):
    lines = ["| N | published (s = 1) | " + " | ".join(n for _, n in BETTER) + " |", "|---|---|" + "---|" * len(BETTER)]
    for N in SHOTS:
        row = [NL[N], fmt(*count(R, CELLS, N, "compliant", m, "JM"))]
        row += [fmt(*count(B, CELLS, N, k, None, "JM")) for k, _ in BETTER]
        lines.append("| " + " | ".join(row) + " |")
    get = lambda X, N, mm: X["shots"][N] if mm is None else X["shots"][N][mm]
    hi = lambda X, k, mm: max(get(X[(f, L, c)], N, mm)[k]["JM"] / get(X[(f, L, c)], N, mm)[k]["n"]
                              for f, L in CELLS for c in range(5) for N in SHOTS)
    lines += ["", f"Max per circuit (1,000 runs per circuit, over the 6 N): published {100 * hi(R, 'compliant', m):.1f}%, "
              + ", ".join(f"{n} {100 * hi(B, k, None):.1f}%" for k, n in BETTER)]
    return "\n".join(lines)


def table(R, cells, opts, shots=SHOTS, score=False):
    one = len(opts) == 1
    lines = ["| N | " + ("" if one else "setting | ") + ("scores | " if score else "") + "FP (compliant) | " + HEAD + " |",
             "|---|" + ("" if one else "---|") + ("---|" if score else "") + "---|" + "---|" * len(SC)]
    for N in shots:
        for name, m, k in opts:
            row = [NL[N]] + ([] if one else [name]) + ([SCORE[k]] if score else [])
            row += [fmt(*count(R, cells, N, sc, m, k)) for sc in ["compliant"] + SC]
            lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines) + "\n"


def violations(R):
    lines = ["| Scenario | Violating circuits |", "|---|---|"]
    for sc in SC:
        nv = sum(1 for fam, L in CELLS for c in range(5) if len(R[(fam, L, c)]["truth"][sc]) > 0)
        lines.append(f"| {NAME[sc]} | {nv}/60 |")
    return "\n".join(lines) + "\n"


def loss(R, opts, shots=("10000", "20000", "50000")):
    lines = ["| N | Detector | " + HEAD + " | Max loss |", "|---|---|" + "---|" * len(SC) + "---|"]
    worst = {}
    for N in shots:
        r = {(name, sc): pct(*count(R, CELLS, N, sc, m, k)) for name, m, k in opts for sc in SC}
        for name, _, _ in opts:
            g = [r[(name, sc)] - max(r[(x, sc)] for x, _, _ in opts) for sc in SC]
            i = min(range(len(SC)), key=lambda j: g[j])
            worst[name] = min(worst.get(name, (0, "", "")), (g[i], NAME[SC[i]], NL[N]))
            lines.append(f"| {NL[N]} | {name} | " + " | ".join(f"{v:+.1f}" if v < -0.05 else "0" for v in g)
                         + f" | {g[i]:+.1f} |")
    lines += ["", "| Detector | Max loss over N >= 10k |", "|---|---|"]
    for name, _, _ in opts:
        v, s, N = worst[name]
        lines.append(f"| {name} | {v:+.1f}%p ({s}, N = {N}) |" if v < -0.05 else f"| {name} | 0 |")
    return "\n".join(lines) + "\n"


def fpr_cells(R, opts):
    lines = ["| Setting | Pooled FP rate range (%) | Min FP rate over family-depth cells (%) | Max FP rate over family-depth cells (%) |", "|---|---|---|---|"]
    for name, m, k in opts:
        tot = [pct(*count(R, CELLS, N, "compliant", m, k)) for N in SHOTS]
        per = [pct(*count(R, [c], N, "compliant", m, k)) for N in SHOTS for c in CELLS]
        lines.append(f"| {name} | {min(tot):.2f} ~ {max(tot):.2f} | {min(per):.1f} | {max(per):.1f} |")
    return "\n".join(lines) + "\n"


def acc_table(S):
    keys = [("f_eps0", "f, ε = 0"), ("D_eps0", "D, ε = 0"), ("rel", r"D, ε = 0 (relative to max \|D\|)"),
            ("f_main", "f, main ε (1e-5)"), ("D_main", "D, main ε (1e-4)"), ("max_abs_D", r"max \|D\|")]
    lines = ["| Family | L | " + " | ".join(k[1] for k in keys) + " |", "|---|---|" + "---|" * len(keys)]
    allv = {k: [] for k, _ in keys}
    f = lambda k, v: f"{100 * max(v):.1f}%" if k == "rel" else f"{max(v):.1e}"
    for fam, L in CELLS:
        v = {k: [] for k, _ in keys}
        for c in range(5):
            a = S[(fam, L, c)]["accuracy"]
            for k, _ in keys:
                v[k].append(a["D_eps0"] / a["max_abs_D"] if k == "rel" else a[k])
        for k, _ in keys:
            allv[k] += v[k]
        lines.append(f"| {FNAME[fam]} | {L} | " + " | ".join(f(k, v[k]) for k, _ in keys) + " |")
    lines.append("| All | | " + " | ".join(f(k, allv[k]) for k, _ in keys) + " |")
    return "\n".join(lines) + "\n"


EPSL = [("0", "0"), ("1e-05", "10⁻⁵"), ("1e-04", "10⁻⁴"), ("1e-03", "10⁻³")]
RUN = {"f": {"0": "f_0", "1e-05": "main", "1e-04": "f_1e-04", "1e-03": "f_1e-03"},
       "D": {"0": "D_0", "1e-05": "D_1e-05", "1e-04": "main", "1e-03": "D_1e-03"}}


def eps_table(S, which):
    import numpy as np
    E, top, A = {}, {}, {}
    for fam, L in CELLS:
        for c in range(5):
            circ = f"{fam}_L{L}_c{c}"
            e = json.load(open(f"{DE if which == 'f' else DED}/{circ}.json"))
            acc = S[(fam, L, c)]["accuracy"]
            e["0"] = {"max": acc[f"{which}_eps0"]}
            E[(fam, L, c)] = e
            top[(fam, L, c)] = (np.abs(np.load(f"{D}/{circ}/exact_t0.0_probs.npz")["f"]).max() if which == "f"
                                else acc["max_abs_D"])
            A[(fam, L, c)] = json.load(open(f"{DEA}/{circ}.json"))
    head = [f"ε {n}, L = {L}" for _, n in EPSL for L in LS]
    lines = ["| Family | " + " | ".join(head) + " |", "|---|" + "---|" * len(head)]
    for fam in FAMS:
        lines.append(f"| {FNAME[fam]} | " + " | ".join(
            f"{max(E[(fam, L, c)][k]['max'] for c in range(5)):.1e}" for k, _ in EPSL for L in LS) + " |")
    keys = lambda L: [(f, L, c) for f in FAMS for c in range(5)]
    lines.append("| Relative error, median | " + " | ".join(
        f"{100 * np.median([E[x][k]['max'] / top[x] for x in keys(L)]):.2g}%" for k, _ in EPSL for L in LS) + " |")
    cells = []
    for k, _ in EPSL:
        for L in LS:
            r = np.array([A[x][RUN[which][k]]["compliant"]["JM"] / A[x][RUN[which][k]]["compliant"]["n"] * 100
                          for x in keys(L)])
            fm = ".2f" if r.mean() < 10 else ".1f"
            cells.append(f"{r.mean():{fm}} ± {r.std(ddof=1):{fm}}%")
    lines.append("| FP rate, N = 50k | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def cov_table():
    import numpy as np
    import hwm
    import main_sim as M
    ks = [("cov_0", "0"), ("main", "10⁻³"), ("cov_1e-02", "10⁻²"), ("cov_1e-01", "10⁻¹")]
    A, top = {}, {}
    for fam, L in CELLS:
        for c in range(5):
            circ = f"{fam}_L{L}_c{c}"
            A[(fam, L, c)] = json.load(open(f"{DEC}/{circ}.json"))
            A[(fam, L, c)]["cov_1e-01"] = json.load(open(f"{DEC1}/{circ}.json"))["cov_1e-01"]
            reg = M.load(f"data/circuits/n8/{circ}")[1]
            X = hwm.signs(reg)
            z = np.load(f"{D}/{circ}/exact_t0.0_probs.npz")
            p = z["p_compliant"] / z["p_compliant"].sum()
            m = p @ X
            S = (X * p[:, None]).T @ X - np.outer(m, m)
            top[(fam, L, c)] = np.abs(S - np.diag(np.diag(S))).max()
    head = [f"ε {n}, L = {L}" for _, n in ks for L in LS]
    lines = ["| Family | " + " | ".join(head) + " |", "|---|" + "---|" * len(head)]
    for fam in FAMS:
        lines.append(f"| {FNAME[fam]} | " + " | ".join(
            f"{max(A[(fam, L, c)][k]['cov_err'] for c in range(5)):.1e}" for k, _ in ks for L in LS) + " |")
    keys = lambda L: [(f, L, c) for f in FAMS for c in range(5)]
    lines.append("| Relative error, median | " + " | ".join(
        f"{100 * np.median([A[x][k]['cov_err'] / top[x] for x in keys(L)]):.2g}%" for k, _ in ks for L in LS) + " |")
    cells = []
    for k, _ in ks:
        for L in LS:
            r = np.array([A[x][k]["compliant"]["JM"] / A[x][k]["compliant"]["n"] * 100 for x in keys(L)])
            cells.append(f"{r.mean():.2f} ± {r.std(ddof=1):.2f}%")
    lines.append("| FP rate, N = 50k | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def eps_detect():
    import numpy as np
    names = [("main", "main ε"), ("f_0", "f, ε = 0"), ("f_1e-04", "f, ε = 1e-4"), ("f_1e-03", "f, ε = 1e-3"),
             ("D_0", "D, ε = 0"), ("D_1e-05", "D, ε = 1e-5"), ("D_1e-03", "D, ε = 1e-3")]
    A = {(f, L, c): json.load(open(f"{DEA}/{f}_L{L}_c{c}.json")) for f, L in CELLS for c in range(5)}
    lines = ["| Case | " + " | ".join(f"L = {L}" for L in LS) + " |", "|---|" + "---|" * len(LS)]
    for v, n in names:
        row = []
        for L in LS:
            r = np.array([np.mean([A[(f, L, c)][v][s]["JM"] / A[(f, L, c)][v][s]["n"] for s in SC]) * 100
                          for f in FAMS for c in range(5)])
            row.append(f"{r.mean():.1f} ± {r.std(ddof=1):.1f}%")
        lines.append(f"| {n} | " + " | ".join(row) + " |")
    return "\n".join(lines) + "\n"


COMP = [("basic", "difference D + independent shot noise"), ("corr", "+ correlated shot noise"), ("approx", "+ gradient D (= approximate)"),
        ("exact", "exact")]


def comp_table(S):
    lines = ["| N | " + " | ".join(n for _, n in COMP) + " |", "|---|" + "---|" * len(COMP)]
    for N in SHOTS:
        row = [NL[N]]
        for m, _ in COMP:
            per = [pct(*count(S, [c], N, "compliant", m, "JM")) for c in CELLS]
            row.append(f"{fmt(*count(S, CELLS, N, 'compliant', m, 'JM'))} [max {max(per):.1f}]")
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines) + "\n"


def comp_by_L(S):
    lines = ["| L | " + " | ".join(f"N = {NL[N]}" for N in SHOTS) + " |", "|---|" + "---|" * len(SHOTS)]
    for L in LS:
        cells = [(f, L) for f in FAMS]
        lines.append(f"| {L} | " + " | ".join(" / ".join(f"{pct(*count(S, cells, N, 'compliant', m, 'JM')):.1f}"
                                                         for m, _ in COMP) for N in SHOTS) + " |")
    return "\n".join(lines) + "\n"


SCORE = {"JM": "T", "J": "F", "M": "A"}
JUDGES = [("VeriQal", None, "JM"), ("VeriQal w/o A", None, "J"), ("VeriQal w/o F", None, "M")]
F_ALONE = [("F", "main", "J"), ("per-statistic check", "range_check", "flag")]
A_ALONE = [("A", "main", "M"), ("OCSVM", "ocsvm", "flag"), ("IF", "iforest", "flag"), ("logistic regression", "logistic", "flag"),
           ("MLP", "mlp", "flag")]
F_WITH_A = [("VeriQal", "main", "JM"), ("per-statistic check + A", "range_check", "JM")]
A_WITH_F = [("VeriQal", "main", "JM"), ("F + OCSVM", "ocsvm", "JM"), ("F + IF", "iforest", "JM"),
            ("F + logistic regression", "logistic", "JM"), ("F + MLP", "mlp", "JM")]
S2_FPR = [("VeriQal", "main", "JM"), ("VeriQal w/o A", "main", "J"), ("VeriQal w/o F", "main", "M")] + F_ALONE[1:]     + A_ALONE[1:] + F_WITH_A[1:] + A_WITH_F[1:]
NOTE = "Values: flagged/total (%). False positives over 60,000 compliant runs per N (60 circuits x 1,000), detections over 6,000 violating runs per scenario (60 circuits x 100)."

if __name__ == "__main__":
    R, S, T, B = load("exact"), load("s3b"), load("s2"), load("better")
    assert len(R) == 60 and len(S) == 60 and len(T) == 60 and len(B) == 60, (len(R), len(S), len(T), len(B))
    out = ["<!-- generated by src/tables_8q.py -->", ""]
    out += ["## Exact detector, Sec. VI-D. 8-qubit FP and detection rates, T (60 circuits pooled)", "", NOTE, "",
            table(R, CELLS, [("T", None, "JM")]), ""]
    out += ["## Exact detector, Sec. VI-D. Circuits that violate the promise per scenario (of 60)", "", violations(R), ""]
    for fam, L in CELLS:
        out += [f"## Exact detector, per family and depth: {FNAME[fam]}, L = {L}", "",
                "Values: flagged/total (%). False positives over 5,000 compliant runs (5 circuits x 1,000), detections over "
                "500 violating runs per scenario (5 circuits x 100).", "", table(R, [(fam, L)], [("T", None, "JM")]), ""]
    out += ["## Exact detector, Sec. VI-C. Detectors: VeriQal / VeriQal w/o A / VeriQal w/o F (N = 50k, 60 circuits pooled)", "",
            NOTE + " All three detectors use the same test runs and the same synthetic datasets.", "", table(R, CELLS, JUDGES, ("50000",), score=True), ""]
    out += ["## Exact detector, Sec. VI-C. Loss against the best detector (%p, N >= 10k)", "",
            "Difference from the highest detection rate of the three detectors per (N, scenario).", "", loss(R, JUDGES), ""]
    out += ["## Exact detector, Sec. VI-C. FP rate per design choice (range over the 6 N of the 60-circuit pool, min and max over family-depth cells)", "",
            fpr_cells(T, S2_FPR), ""]
    out += ["## Sec. VI-B. FP rate of compliant runs better than published (T, 60 circuits pooled)", "",
            "Values: false positives/compliant runs (%). The threshold is the one calibrated at the published values; only the device noise of the compliant runs changes: "
            "all items at half the published value, each item uniform in [0, 1] per run, each item 0 or 1 per run (equal odds).", "",
            better_table(R, B), ""]
    out += ["## Sec. VI-C. Statistics: coupled pairs vs all pairs (T, exact)", "",
            NOTE + " Statistics: coupled pairs 15 (8 single + 7 pairs), all pairs 36 (8 single + 28 pairs).", "",
            table(T, CELLS, [("coupled pairs", "main", "JM"), ("all pairs", "all_pairs", "JM")]), ""]
    out += ["## Sec. VI-C. Sensitivity: gradient vs difference (T, exact)", "",
            NOTE + " Gradient = central difference (h = 1e-3); difference = output with item k off minus reference output.", "",
            table(T, CELLS, [("gradient", "main", "JM"), ("difference", "difference_D", "JM")]), ""]
    out += ["## Exact detector, Sec. VI-C. Joint fit: F vs per-statistic check (score alone)", "",
            NOTE + " Per-statistic score = excess over the first-order range [f + sum min(0, D), f + sum max(0, D)] / shot noise, "
            "maximum over statistics. First-order model, range [0, 1] and shot noise as in F.", "",
            table(T, CELLS, F_ALONE), ""]
    out += ["## Exact detector, Sec. VI-C. Combined with A", "", NOTE, "", table(T, CELLS, F_WITH_A), ""]
    out += ["## Exact detector, Sec. VI-C. A vs one-class and supervised scores (score alone)", "",
            NOTE + " Training data: compliant = the 1,000 A training runs, violating = 1,000 runs with 1-4 items at 1.2-5x the published value (independent of the test "
            "scenarios, used by the supervised scores only). OCSVM, IF, LR and MLP settings chosen on 200 compliant + 200 violating validation runs, then retrained on all.", "",
            table(T, CELLS, A_ALONE), ""]
    out += ["## Exact detector, Sec. VI-C. Combined with F", "", NOTE, "", table(T, CELLS, A_WITH_F), ""]
    out += ["## Approximate detector, Sec. VI-D. Prediction accuracy (max absolute error against exact simulation; max over the 5 circuits of each family-depth cell)", "",
            acc_table(S), ""]
    out += ["## Sec. VI-D. Error of f and FP rate against ε (max absolute error over the 5 circuits; relative error = max error of a circuit / its max |f|, "
            "median over the 20 circuits of each L; FP rate with only f changed, N = 50k, T, mean +- std over 20 circuits)", "", eps_table(S, "f"), ""]
    out += ["## Sec. VI-D. Error of D and FP rate against ε (relative error = max error of a circuit / its max |D|; only D changed; otherwise as for f)",
            "", eps_table(S, "D"), ""]
    out += ["## Sec. VI-D. Covariance error and FP rate against the ε of the products of the shot-noise covariance (max absolute error against the covariance of the exact distribution, max over 5 circuits; "
            "relative error = max error of a circuit / its max off-diagonal |covariance|; only the product ε changed; otherwise as for f)", "", cov_table(), ""]
    out += ["## Approximate detector, Sec. VI-D. Detection rate per ε (N = 50k, T, mean over the 6 scenarios per circuit, mean +- std over the 20 circuits of each L)", "",
            eps_detect(), ""]
    out += ["## Sec. VI-D. Exact vs approximate detector (T)", "",
            NOTE + " Both detectors are calibrated and trained on the same test data (same seeds).", "",
            table(S, CELLS, [("exact", "exact", "JM"), ("approx", "approx", "JM")]), ""]
    out += ["## Approximate detector, Sec. VI-D. FP rate per component (T; 60,000 runs pooled, [max] = max over the 12 family-depth cells, %)", "", comp_table(S), ""]
    out += ["## Approximate detector, Sec. VI-D. FP rate per component and L (T; 20,000 runs per L, four families pooled)", "",
            "Values: difference D + independent shot noise / + correlated shot noise / + gradient D (approximate) / exact (%).", "", comp_by_L(S), ""]
    out += ["## Sec. VI-D. Sensitivity: difference vs gradient (T, approximate, both with correlated shot noise)", "", NOTE, "",
            table(S, CELLS, [("difference D", "corr", "JM"), ("gradient D", "approx", "JM")]), ""]
    open(sys.argv[1], "w", encoding="utf-8").write("\n".join(out))
