# summary of our replications: test F1 (held-out), the in-sample F1 (like the papers)
# and the optimistic oracle numbers if oracle.py was run -> results/replication_summary.md
import statistics
from pathlib import Path

import report
from report import load, area, value_at_fraction

BASE = Path(__file__).parent
RUNS = ["msm_all", "msmp", "msmp_plus"]


# average curve over the seeds (19 settings + MSM on all pairs)
def curve(results, run, seeds, key="F1", frac="fraction"):
    n = len(results[run][seeds[0]]["settings"])
    pts = []
    for k in range(n):
        rows = [results[run][s]["settings"][k] for s in seeds]
        pts.append((statistics.mean(r[frac] for r in rows),
                    statistics.mean(r[key] if key != "train_F1" else r["params"]["train_F1"] for r in rows)))
    end = [results["msm_all"][s]["settings"][0] for s in seeds]
    pts.append((1.0, statistics.mean(r[key] if key != "train_F1" else r["params"]["train_F1"] for r in end)))
    return sorted(pts)


def main():
    lines = ["# Our replications of MSM, MSMP and MSMP+ (test seeds)\n"]
    for cleaning in ("paper", "ours"):
        results = load(BASE / "results" / f"replication_{cleaning}" / "raw")
        seeds = sorted(set.intersection(*[set(s for s in results[r] if s < 100) for r in RUNS])) if all(results.get(r) for r in RUNS) else []
        if not seeds:
            continue
        lines.append(f"## Cleaning: {cleaning} ({len(seeds)} bootstraps)\n")
        m_test = [results["msm_all"][s]["settings"][0]["F1"] for s in seeds]
        m_in = [results["msm_all"][s]["settings"][0]["params"]["train_F1"] for s in seeds]
        lines.append(f"MSM on all pairs: test F1 {statistics.mean(m_test):.3f} (sd {statistics.stdev(m_test):.3f}); "
                     f"papers-style in-sample F1 {statistics.mean(m_in):.3f}\n")
        oracle = load(BASE / "results" / f"oracle_{cleaning}" / "raw")
        o_ok = all(set(seeds) <= set(oracle.get(r, {})) for r in RUNS)
        if o_ok:
            o_m = [oracle["msm_all"][s]["settings"][0]["F1"] for s in seeds]
            lines.append(f"ORACLE / hindsight (grid point chosen on the test set itself, NOT an honest result): "
                         f"MSM all pairs {statistics.mean(o_m):.3f}\n")
        lines.append("| Run | test F1 @0.1% | test F1 @5% | test AUC F1 | in-sample F1 @5% (papers-style) | ORACLE F1 @0.1% / @5% (hindsight) |")
        lines.append("|---|---|---|---|---|---|")
        for run in ("msmp", "msmp_plus"):
            c = curve(results, run, seeds)
            ci = curve(results, run, seeds, key="train_F1", frac="train_fraction")
            xs, ys = [p[0] for p in c], [p[1] for p in c]
            auc = sum((x1 - x0) * (y0 + y1) / 2 for (x0, y0), (x1, y1) in zip([(0.0, 0.0)] + c, c))
            f = lambda v: "-" if v is None else f"{v:.3f}"
            oc = "-"
            if o_ok:
                co = curve(oracle, run, seeds)
                oc = f"{f(value_at_fraction([p[0] for p in co], [p[1] for p in co], 0.001))} / {f(value_at_fraction([p[0] for p in co], [p[1] for p in co], 0.05))}"
            lines.append(f"| {run} | {f(value_at_fraction(xs, ys, 0.001))} | {f(value_at_fraction(xs, ys, 0.05))} | "
                         f"{auc:.4f} | {f(value_at_fraction([p[0] for p in ci], [p[1] for p in ci], 0.05))} | {oc} |")
        lines.append("")
    text = "\n".join(lines)
    (BASE / "results" / "replication_summary.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
