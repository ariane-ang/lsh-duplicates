# figures, tables and the two hypothesis tests for final evaluation
# input: results/final/raw (from final.py), output: summary.md, curve csvs and figures in results/final
# usage: python report.py  (or --raw <folder> --out <folder> for the other runs)

import argparse
import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from evaluate import value_at_fraction

BASE = Path(__file__).parent
SEEDS = list(range(0, 20))

LSH_RUNS = ["attr_mw", "msmp_plus", "attr", "attr_words"]
ENDPOINT = {"attr_mw": "msm_all", "msmp_plus": "msm_all", "attr": "msm_all", "attr_words": "msm_all",
            "msmp_plus_origclean": "msm_all_origclean"}
LABELS = {"attr_mw": "attr_mw (new method)",
          "msmp_plus": "MSMP+ model words (benchmark)",
          "attr": "attr (ablation: no title model words)",
          "attr_words": "attr_words (robustness: all title words)",
          "msmp_plus_origclean": "MSMP+ model words, MSMP+ cleaning only"}
BENCHMARK = "msmp_plus"
MEASURES = ["PC", "PQ", "F1*", "F1_perfect", "F1"]
ANCHORED = {"PC", "F1*", "F1_perfect", "F1"}   # these start at (0, 0)
REPORTED_MSM = 0.525                            # MSMP / MSMP+ papers, their own protocol

# chart styling (validated categorical palette, fixed order; secondary encoding by marker/line)
COLORS = {"attr_mw": "#257de0", "msmp_plus": "#f47230", "attr": "#00b894", "attr_words": "#8e5cd9",
          "msmp_plus_origclean": "#f2a600"}
MARKERS = {"attr_mw": "o", "msmp_plus": "s", "attr": "^", "attr_words": "v", "msmp_plus_origclean": "D"}
LINESTYLES = {"attr_mw": "-", "msmp_plus": "-", "attr": "--", "attr_words": "-.", "msmp_plus_origclean": ":"}
INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


# ---------------------------------------------------------------------------
# Loading and curves
# ---------------------------------------------------------------------------

def load(raw_dir):
    results = defaultdict(dict)   # run -> seed -> result
    for path in sorted(Path(raw_dir).glob("*_seed*.json")):
        r = json.load(open(path))
        results[r["run"]][r["seed"]] = r
    return results


# the curve of one bootstrap: its 19 settings plus MSM on all pairs at the end
def seed_curve(results, run, seed):
    rows = list(results[run][seed]["settings"]) + list(results[ENDPOINT[run]][seed]["settings"])
    return sorted(rows, key=lambda row: row["fraction"])


# average over the seeds per setting, with MSM on all pairs as the last point
def average_curve(results, run, seeds):
    n_settings = len(results[run][seeds[0]]["settings"])
    curve = []
    for k in range(n_settings):
        rows = [results[run][s]["settings"][k] for s in seeds]
        point = {"b": rows[0]["b"], "r": rows[0]["r"], "t": rows[0]["t"]}
        for m in ["fraction"] + MEASURES + ["precision", "recall"]:
            point[m] = statistics.mean(row[m] for row in rows)
        curve.append(point)
    end_rows = [results[ENDPOINT[run]][s]["settings"][0] for s in seeds]
    end = {"b": None, "r": None, "t": None}
    for m in ["fraction"] + MEASURES + ["precision", "recall"]:
        end[m] = statistics.mean(row[m] for row in end_rows)
    curve.append(end)
    return sorted(curve, key=lambda p: p["fraction"])


# area under the curve with the trapezoid rule (starting at (0, 0) for the measures that should)
def area(curve, measure):
    pts = [(p["fraction"], p[measure]) for p in curve]
    if measure in ANCHORED:
        pts = [(0.0, 0.0)] + pts
    pts = sorted(pts)
    return sum((x1 - x0) * (y0 + y1) / 2 for (x0, y0), (x1, y1) in zip(pts, pts[1:]))


def value_at(curve, measure, target):
    return value_at_fraction([p["fraction"] for p in curve], [p[measure] for p in curve], target)


# ---------------------------------------------------------------------------
# One-sided Wilcoxon signed-rank test (x > y), as in the MSM paper
# ---------------------------------------------------------------------------

# one sided wilcoxon signed rank test (x bigger than y), paired over the bootstraps
# exact p-value without ties, otherwise the normal approximation
def wilcoxon_greater(x, y):
    d = [a - b for a, b in zip(x, y) if a != b]
    n = len(d)
    if n == 0:
        return 0.0, 1.0, 0, "no non-zero differences"
    absd = [abs(v) for v in d]
    order = sorted(range(n), key=lambda i: absd[i])
    ranks = [0.0] * n
    tie_sizes = []
    i = 0
    while i < n:
        j = i
        while j + 1 < n and absd[order[j + 1]] == absd[order[i]]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2 + 1
        tie_sizes.append(j - i + 1)
        i = j + 1
    w_plus = sum(r for r, v in zip(ranks, d) if v > 0)

    if max(tie_sizes) == 1 and n <= 50:
        max_sum = n * (n + 1) // 2
        counts = [0] * (max_sum + 1)
        counts[0] = 1
        for k in range(1, n + 1):
            for s in range(max_sum, k - 1, -1):
                counts[s] += counts[s - k]
        p = sum(counts[s] for s in range(int(round(w_plus)), max_sum + 1)) / 2 ** n
        return w_plus, p, n, "exact"
    mean = n * (n + 1) / 4
    var = n * (n + 1) * (2 * n + 1) / 24 - sum(t ** 3 - t for t in tie_sizes) / 48
    z = (w_plus - mean - 0.5) / math.sqrt(var)
    p = 0.5 * math.erfc(z / math.sqrt(2))
    return w_plus, p, n, "normal approximation"


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def style(ax, xlabel, ylabel, xlim, ylim=(0, 1.02)):
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_xlabel(xlabel, color=INK_2, fontsize=8)
    ax.set_ylabel(ylabel, color=INK_2, fontsize=8)
    ax.tick_params(colors=INK_2, labelsize=7, length=0)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    for side in ["left", "bottom"]:
        ax.spines[side].set_color(AXIS)
        ax.spines[side].set_linewidth(0.6)


def plot_runs(ax, curves, measure, runs):
    for run in runs:
        pts = [(p["fraction"], p[measure]) for p in curves[run]]
        ax.plot([x for x, _ in pts], [y for _, y in pts], LINESTYLES[run], color=COLORS[run],
                linewidth=1.4, marker=MARKERS[run], markersize=3.5, markeredgecolor="white",
                markeredgewidth=0.6, label=LABELS[run], solid_capstyle="round")


def legend(ax, loc="lower right"):
    leg = ax.legend(loc=loc, fontsize=6.5, frameon=False, labelcolor=INK, handlelength=2.6)
    return leg


def make_figures(curves, runs, out_dir, msm_all_f1):
    # Fig. 2 style: pair completeness
    fig, ax = plt.subplots(figsize=(4.8, 3.2))
    plot_runs(ax, curves, "PC", runs)
    style(ax, "Fraction of comparisons", "Pair completeness", (0, 1))
    legend(ax)
    fig.tight_layout(); fig.savefig(out_dir / "fig_pc.png", dpi=200); plt.close(fig)

    # Fig. 3 style: pair quality (zoom 0-0.2)
    fig, ax = plt.subplots(figsize=(4.8, 3.2))
    plot_runs(ax, curves, "PQ", runs)
    top = max(p["PQ"] for run in runs for p in curves[run] if p["fraction"] <= 0.2)
    style(ax, "Fraction of comparisons", "Pair quality", (0, 0.2), (0, top * 1.08))
    legend(ax, "upper right")
    fig.tight_layout(); fig.savefig(out_dir / "fig_pq.png", dpi=200); plt.close(fig)

    # Fig. 4 style: LSH-stage F1 - perfect-similarity F1 (what MSMP+ Fig. 4 shows) and F1*
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))
    plot_runs(axes[0], curves, "F1_perfect", runs)
    style(axes[0], "Fraction of comparisons", "Perfect-similarity F1 (precision 1, recall PC)", (0, 1))
    legend(axes[0])
    plot_runs(axes[1], curves, "F1*", runs)
    top = max(p["F1*"] for run in runs for p in curves[run])
    style(axes[1], "Fraction of comparisons", "F1* (harmonic mean of PQ and PC)", (0, 0.2),
          (0, top * 1.08))
    fig.tight_layout(); fig.savefig(out_dir / "fig_lsh_f1.png", dpi=200); plt.close(fig)

    # Fig. 5 style: final F1 with MSM on all pairs
    fig, ax = plt.subplots(figsize=(4.8, 3.2))
    plot_runs(ax, curves, "F1", runs)
    ax.axhline(msm_all_f1, color=INK_2, linewidth=0.9)
    ax.text(0.99, msm_all_f1 - 0.012, f"MSM, all pairs, this protocol ({msm_all_f1:.3f})",
            ha="right", va="top", fontsize=6.5, color=INK_2)   # below the line: curves lie above it
    ax.axhline(REPORTED_MSM, color=INK_2, linewidth=0.9, linestyle=(0, (1, 2)))
    ax.text(0.99, REPORTED_MSM + 0.012, f"MSM as reported, different protocol ({REPORTED_MSM})",
            ha="right", va="bottom", fontsize=6.5, color=INK_2)
    top = max([p["F1"] for run in runs for p in curves[run]] + [REPORTED_MSM, msm_all_f1])
    style(ax, "Fraction of comparisons", "F1-measure", (0, 1), (0, min(1.0, top * 1.2)))
    legend(ax)
    fig.tight_layout(); fig.savefig(out_dir / "fig_f1.png", dpi=200); plt.close(fig)

    # extra: log scale, where the low fractions are visible
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))
    for ax, measure, label in [(axes[0], "PC", "Pair completeness"), (axes[1], "F1", "F1-measure")]:
        for run in runs:
            pts = [(p["fraction"], p[measure]) for p in curves[run] if p["fraction"] > 0]
            ax.plot([x for x, _ in pts], [y for _, y in pts], LINESTYLES[run], color=COLORS[run],
                    linewidth=1.4, marker=MARKERS[run], markersize=3.5, markeredgecolor="white",
                    markeredgewidth=0.6, label=LABELS[run])
        ax.set_xscale("log")
        lo = min(p["fraction"] for run in runs for p in curves[run] if p["fraction"] > 0)
        style(ax, "Fraction of comparisons (log scale)", label, (lo * 0.7, 1.05))
    axes[1].axhline(msm_all_f1, color=INK_2, linewidth=0.9)
    axes[1].text(0.98, msm_all_f1 - 0.012, f"MSM, all pairs, this protocol ({msm_all_f1:.3f})",
                 ha="right", va="top", fontsize=6.5, color=INK_2, transform=axes[1].get_yaxis_transform())
    axes[1].axhline(REPORTED_MSM, color=INK_2, linewidth=0.9, linestyle=(0, (1, 2)))
    axes[1].text(0.98, REPORTED_MSM + 0.012, f"MSM as reported, different protocol ({REPORTED_MSM})",
                 ha="right", va="bottom", fontsize=6.5, color=INK_2, transform=axes[1].get_yaxis_transform())
    legend(axes[0], "upper left")
    fig.tight_layout(); fig.savefig(out_dir / "fig_overview_logx.png", dpi=200); plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def fmt(v):
    return "-" if v is None else f"{v:.3f}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", default=str(BASE / "results" / "final" / "raw"))
    parser.add_argument("--out", default=str(BASE / "results" / "final"))
    args = parser.parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    results = load(args.raw)

    # completeness check: every run must have every seed
    needed = LSH_RUNS + ["msm_all"]
    missing = {run: [s for s in SEEDS if s not in results.get(run, {})] for run in needed}
    missing = {run: s for run, s in missing.items() if s}
    if missing:
        print("WARNING: incomplete results, missing (run: seeds):", missing)
    runs = [run for run in LSH_RUNS if run in results]
    seeds = [s for s in SEEDS if all(s in results.get(run, {}) for run in needed if run in results)]
    print(f"using {len(seeds)} seeds: {seeds}")

    curves = {run: average_curve(results, run, seeds) for run in runs}
    msm_all_f1 = statistics.mean(results["msm_all"][s]["settings"][0]["F1"] for s in seeds)

    # table view: averaged curves
    for run in runs:
        with open(out_dir / f"curve_{run}.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=curves[run][0].keys())
            writer.writeheader()
            writer.writerows(curves[run])

    # summary: values at 0.1% and 5%, areas, % improvement vs the benchmark
    summary = []
    for run in runs:
        row = {"run": run, "label": LABELS[run]}
        for m in MEASURES:
            row[f"{m}@0.1%"] = value_at(curves[run], m, 0.001)
            row[f"{m}@5%"] = value_at(curves[run], m, 0.05)
            row[f"AUC_{m}"] = area(curves[run], m)
        summary.append(row)
    bench = next(r for r in summary if r["run"] == BENCHMARK)
    for row in summary:
        for m in MEASURES:
            row[f"AUC_{m}_improvement_%"] = 100 * (row[f"AUC_{m}"] - bench[f"AUC_{m}"]) / bench[f"AUC_{m}"]
    with open(out_dir / "summary.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=summary[0].keys())
        writer.writeheader()
        writer.writerows(summary)

    # per-bootstrap values for the tests (pre-registered H1 and H2)
    auc_new = [area(seed_curve(results, "attr_mw", s), "F1") for s in seeds]
    auc_bench = [area(seed_curve(results, BENCHMARK, s), "F1") for s in seeds]
    f1_5_new = [value_at(seed_curve(results, "attr_mw", s), "F1", 0.05) for s in seeds]
    f1_all = [results["msm_all"][s]["settings"][0]["F1"] for s in seeds]
    h1 = wilcoxon_greater(auc_new, auc_bench)
    h2 = wilcoxon_greater(f1_5_new, f1_all)

    make_figures(curves, runs, out_dir, msm_all_f1)

    # readable summary
    lines = [f"# Final evaluation ({len(seeds)} bootstraps, test sets)", ""]
    for title, suffix in [("Values at 0.1% of comparisons", "@0.1%"), ("Values at 5% of comparisons", "@5%")]:
        lines += [f"## {title}", "", "| Run | " + " | ".join(MEASURES) + " |",
                  "|---|" + "---|" * len(MEASURES)]
        for row in summary:
            lines.append(f"| {row['label']} | " + " | ".join(fmt(row[m + suffix]) for m in MEASURES) + " |")
        lines.append("")
    lines += ["## Area under the curve (fraction 0-1) and improvement vs the benchmark", "",
              "| Run | " + " | ".join(f"AUC {m}" for m in MEASURES) + " |",
              "|---|" + "---|" * len(MEASURES)]
    for row in summary:
        cells = [f"{row['AUC_' + m]:.4f} ({row['AUC_' + m + '_improvement_%']:+.1f}%)" for m in MEASURES]
        lines.append(f"| {row['label']} | " + " | ".join(cells) + " |")
    sd = statistics.stdev(f1_all) if len(f1_all) > 1 else 0.0
    lines += ["", f"MSM on all pairs (this protocol): F1 = {msm_all_f1:.3f} (sd over bootstraps {sd:.3f}); "
              f"reported in the papers (their protocol): {REPORTED_MSM}", "",
              "## Pre-registered tests (one-sided Wilcoxon signed-rank, paired over bootstraps, alpha 0.05)", ""]
    for name, desc, x, y, res in [
            ("H1", "area under the F1 curve: attr_mw > benchmark", auc_new, auc_bench, h1),
            ("H2", "F1 at 5%: attr_mw > MSM on all pairs", f1_5_new, f1_all, h2)]:
        wins = sum(a > b for a, b in zip(x, y))
        lines.append(f"- {name} ({desc}): mean {statistics.mean(x):.3f} vs {statistics.mean(y):.3f}; "
                     f"attr_mw higher in {wins}/{len(x)} bootstraps; W+ = {res[0]:.1f}, n = {res[2]}, "
                     f"p = {res[1]:.4g} ({res[3]}) -> {'significant' if res[1] < 0.05 else 'not significant'}")
    text = "\n".join(lines) + "\n"
    (out_dir / "summary.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
