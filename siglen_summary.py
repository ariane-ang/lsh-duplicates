# table for the signature length side check -> results/siglen_summary.md
import json
import statistics
from pathlib import Path

from fixed_budget import at
from report import wilcoxon_greater

BASE = Path(__file__).parent
PIPES = {"frozen": "results/final/raw", "replication": "results/replication_ours/raw"}


def load(d, run):
    return {json.load(open(f))["seed"]: json.load(open(f)) for f in (BASE / d).glob(f"{run}_seed*.json")}


def auc(res, endpoint):
    pts = sorted([(r["fraction"], r["F1"]) for r in res["settings"]] + [(1.0, endpoint)])
    pts = [(0.0, 0.0)] + pts
    return sum((x1 - x0) * (y0 + y1) / 2 for (x0, y0), (x1, y1) in zip(pts, pts[1:]))


def main():
    L = ["# MSMP+ signature length, n = 720 vs about 50% of the vocabulary (test seeds)\n",
         "Fixed-budget values are count-based estimates (fixed_budget.py); '-' if a bootstrap's curve does not reach the budget.\n"]
    for pipe, base in PIPES.items():
        ref, ends = load(base, "msmp_plus"), load(base, "msm_all")
        L += [f"## {pipe} pipeline\n", "| n | bootstraps | PC @0.1% | F1 @0.1% | PC @5% | F1 @5% | AUC F1 | AUC higher than n = 720 / lower | p (higher) | p (lower) |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        variants = [("720 (used)", ref)]
        for v, label in (("test", "about 50% of test vocabulary"), ("all", "about 50% of whole vocabulary")):
            d = load(f"results/siglen_{v}_{pipe}/raw", "msmp_plus")
            if d:
                ns = sorted({x["signature_length"] for x in d.values()})
                variants.append((f"{label} ({ns[0]}-{ns[-1]})" if len(ns) > 1 else f"{label} ({ns[0]})", d))
        seeds = sorted(set.intersection(*[set(d) for _, d in variants]))
        a720 = [auc(ref[s], ends[s]["settings"][0]["F1"]) for s in seeds]
        for name, d in variants:
            row = []
            for t in (0.001, 0.05):
                vals = [at(d[s], t) for s in seeds]
                vals = [x for x in vals if x]
                row += [f"{statistics.mean(x['PC'] for x in vals):.3f}" if vals else "-",
                        f"{statistics.mean(x['F1'] for x in vals):.3f} ({len(vals)})" if vals else "-"]
            au = [auc(d[s], ends[s]["settings"][0]["F1"]) for s in seeds]
            if d is ref:
                extra = "| | "
            else:
                extra = (f"{sum(a > b for a, b in zip(au, a720))} / {sum(a < b for a, b in zip(au, a720))} | "
                         f"{wilcoxon_greater(au, a720)[1]:.3f} | {wilcoxon_greater(a720, au)[1]:.3f}")
            L.append(f"| {name} | {len(seeds)} | {' | '.join(row)} | {statistics.mean(au):.4f} | {extra} |")
        L.append("")
    text = "\n".join(L)
    (BASE / "results" / "siglen_summary.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
