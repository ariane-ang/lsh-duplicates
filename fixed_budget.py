# measures at a fixed budget (0.1% and 5% of comparisons), worked out per bootstrap from the counts:
# interpolate how many duplicates LSH found at that fraction, then PQ = found / comparisons,
# PC = found / true, F1* from those two. these are estimates between two measured settings
# usage: python fixed_budget.py [raw folder]   (default results/final/raw)
import json
import statistics
import sys
from pathlib import Path

RUNS = ["attr_mw", "msmp_plus", "attr", "attr_words"]


def interp(points, target):
    points = sorted(points)
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        if x0 <= target <= x1:
            return y0 if x1 == x0 else y0 + (y1 - y0) * (target - x0) / (x1 - x0)
    return None


def at(result, target):
    n, t = result["n_test"], result["true_test"]
    all_pairs = n * (n - 1) / 2
    rows = result["settings"]
    found = interp([(r["fraction"], r["found"]) for r in rows], target)
    if found is None:
        return None
    f1 = interp([(r["fraction"], r["F1"]) for r in rows], target)
    pc, pq = found / t, found / (target * all_pairs)
    return {"PC": pc, "PQ": pq, "F1*": 2 * pq * pc / (pq + pc) if pq + pc else 0.0,
            "F1_perfect": 2 * pc / (1 + pc), "F1": f1, "PQ_max": t / (target * all_pairs)}


def main():
    raw = Path(sys.argv[1] if len(sys.argv) > 1 else "results/final/raw")
    lines = [f"# Fixed-budget measures from counts, per bootstrap ({raw})\n"]
    for target in (0.001, 0.05):
        lines += [f"## {target:.1%} of comparisons\n", "| Run | bootstraps in range | PC | PQ | F1* | F1_perfect | F1 | PQ upper bound |",
                  "|---|---|---|---|---|---|---|---|"]
        for run in RUNS:
            vals = []
            for f in sorted(raw.glob(f"{run}_seed*.json")):
                v = at(json.load(open(f)), target)
                if v:
                    vals.append(v)
            if not vals:
                lines.append(f"| {run} | 0/20 | - | - | - | - | - | - |")
                continue
            m = {k: statistics.mean(v[k] for v in vals) for k in vals[0]}
            lines.append(f"| {run} | {len(vals)}/20 | {m['PC']:.3f} | {m['PQ']:.4f} | {m['F1*']:.4f} | {m['F1_perfect']:.3f} | {m['F1']:.3f} | {m['PQ_max']:.4f} |")
        lines.append("")
    text = "\n".join(lines)
    print(text)
    return text


if __name__ == "__main__":
    main()
