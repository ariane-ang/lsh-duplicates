# Final evaluation (20 bootstraps, test sets)

## Values at 0.1% of comparisons

| Run | PC | PQ | F1* | F1_perfect | F1 |
|---|---|---|---|---|---|
| attr_mw (our method) | 0.487 | 0.152 | 0.229 | 0.652 | 0.423 |
| MSMP+ model words (benchmark) | 0.046 | 0.015 | 0.022 | 0.087 | 0.026 |

## Values at 5% of comparisons

| Run | PC | PQ | F1* | F1_perfect | F1 |
|---|---|---|---|---|---|
| attr_mw (our method) | 0.968 | 0.008 | 0.015 | 0.984 | 0.374 |
| MSMP+ model words (benchmark) | 0.555 | 0.004 | 0.007 | 0.705 | 0.311 |

## Area under the curve (fraction 0-1) and improvement vs the benchmark

| Run | AUC PC | AUC PQ | AUC F1* | AUC F1_perfect | AUC F1 |
|---|---|---|---|---|---|
| attr_mw (our method) | 0.9912 (+9.1%) | 0.0022 (+90.2%) | 0.0041 (+83.2%) | 0.9951 (+5.8%) | 0.3674 (+2.2%) |
| MSMP+ model words (benchmark) | 0.9086 (+0.0%) | 0.0011 (+0.0%) | 0.0022 (+0.0%) | 0.9410 (+0.0%) | 0.3594 (+0.0%) |

MSM on all pairs (this protocol): F1 = 0.365 (sd over bootstraps 0.049); reported in the papers (their protocol): 0.525

## Pre-registered tests (one-sided Wilcoxon signed-rank, paired over bootstraps, alpha 0.05)

- H1 (area under the F1 curve: attr_mw > benchmark): mean 0.367 vs 0.359; attr_mw higher in 17/20 bootstraps; W+ = 177.0, n = 20, p = 0.00279 (exact) -> significant
- H2 (F1 at 5%: attr_mw > MSM on all pairs): mean 0.374 vs 0.365; attr_mw higher in 15/20 bootstraps; W+ = 157.0, n = 20, p = 0.02658 (exact) -> significant
