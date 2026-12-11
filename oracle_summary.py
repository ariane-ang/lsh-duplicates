# table: normal (held-out) results next to the optimistic (oracle) ones -> results/oracle_summary.md
import json
import statistics
from pathlib import Path

from fixed_budget import interp
from report import wilcoxon_greater

BASE = Path(__file__).parent
GROUPS = [
    ("Our replications (our cleaning)", "results/replication_ours/raw", "results/oracle_ours/raw", ["msmp", "msmp_plus"]),
    ("Controlled, MSM with IDF (frozen)", "results/final/raw", "results/oracle_controlled_frozen/raw", ["attr_mw", "msmp_plus"]),
    ("Controlled, TMWM without IDF", "results/ablation_tmwm_no_idf/raw", "results/oracle_controlled_tmwm_no_idf/raw", ["attr_mw", "msmp_plus"]),
]
SEEDS = list(range(20))


def load(d):
    out = {}
    for f in (BASE / d).glob("*_seed*.json"):
        r = json.load(open(f))
        out.setdefault(r["run"], {})[r["seed"]] = r
    return out


def f1_at(res, t):
    return interp([(r["fraction"], r["F1"]) for r in res["settings"]], t)


def auc(res, end):
    pts = sorted([(r["fraction"], r["F1"]) for r in res["settings"]] + [(1.0, end)])
    pts = [(0.0, 0.0)] + pts
    return sum((x1 - x0) * (y0 + y1) / 2 for (x0, y0), (x1, y1) in zip(pts, pts[1:]))


def m(xs):
    xs = [x for x in xs if x is not None]
    return f"{statistics.mean(xs):.3f}" + ("" if len(xs) == 20 else f" ({len(xs)})") if xs else "-"


def main():
    L = ["# Honest (held-out) vs ORACLE (MSM parameters chosen on the test set; hindsight, optimistic)\n",
         "Test seeds 0-19. F1 at 0.1% / 5%: per bootstrap, interpolated between measured settings. AUC of F1 with MSM all pairs as endpoint.\n"]
    for title, honest_dir, oracle_dir, runs in GROUPS:
        H, O = load(honest_dir), load(oracle_dir)
        L += [f"## {title}\n", "| Run | honest F1 @0.1% | honest F1 @5% | honest AUC | ORACLE F1 @0.1% | ORACLE F1 @5% | ORACLE AUC |", "|---|---|---|---|---|---|---|"]
        hm = [H["msm_all"][s]["settings"][0]["F1"] for s in SEEDS]
        om = [O["msm_all"][s]["settings"][0]["F1"] for s in SEEDS]
        L.append(f"| MSM all pairs | | {m(hm)} | | | {m(om)} | |")
        aucs = {}
        for run in runs:
            ha = [auc(H[run][s], hm[s]) for s in SEEDS]
            oa = [auc(O[run][s], om[s]) for s in SEEDS]
            aucs[run] = oa
            L.append(f"| {run} | {m([f1_at(H[run][s], 0.001) for s in SEEDS])} | {m([f1_at(H[run][s], 0.05) for s in SEEDS])} | {m(ha)} | "
                     f"{m([f1_at(O[run][s], 0.001) for s in SEEDS])} | {m([f1_at(O[run][s], 0.05) for s in SEEDS])} | {m(oa)} |")
        if "attr_mw" in runs:
            a, b = aucs["attr_mw"], aucs["msmp_plus"]
            L.append(f"\nORACLE H1 (AUC attr_mw > msmp_plus): {statistics.mean(a):.3f} vs {statistics.mean(b):.3f}, "
                     f"higher in {sum(x > y for x, y in zip(a, b))}/20, p = {wilcoxon_greater(a, b)[1]:.2g}")
            f5 = [f1_at(O["attr_mw"][s], 0.05) for s in SEEDS]
            L.append(f"ORACLE H2 (attr_mw @5% > MSM all pairs): {statistics.mean(f5):.3f} vs {statistics.mean(om):.3f}, "
                     f"higher in {sum(x > y for x, y in zip(f5, om))}/20, p = {wilcoxon_greater(f5, om)[1]:.2g}")
        else:
            a, b = aucs["msmp"], aucs["msmp_plus"]
            L.append(f"\nORACLE AUC msmp vs msmp_plus: {statistics.mean(a):.3f} vs {statistics.mean(b):.3f} (msmp higher in {sum(x > y for x, y in zip(a, b))}/20)")
        L.append("")
    text = "\n".join(L)
    (BASE / "results" / "oracle_summary.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
