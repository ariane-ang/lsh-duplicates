# Final evaluation (20 bootstraps, test sets)

## Values at 0.1% of comparisons

| Run | PC | PQ | F1* | F1_perfect | F1 |
|---|---|---|---|---|---|
| attr_mw (our method) | 0.487 | 0.152 | 0.229 | 0.652 | 0.427 |
| MSMP+ model words (benchmark) | 0.046 | 0.015 | 0.022 | 0.087 | 0.030 |

## Values at 5% of comparisons

| Run | PC | PQ | F1* | F1_perfect | F1 |
|---|---|---|---|---|---|
| attr_mw (our method) | 0.968 | 0.008 | 0.015 | 0.984 | 0.364 |
| MSMP+ model words (benchmark) | 0.555 | 0.004 | 0.007 | 0.705 | 0.296 |

## Area under the curve (fraction 0-1) and improvement vs the benchmark

| Run | AUC PC | AUC PQ | AUC F1* | AUC F1_perfect | AUC F1 |
|---|---|---|---|---|---|
| attr_mw (our method) | 0.9912 (+9.1%) | 0.0022 (+90.2%) | 0.0041 (+83.2%) | 0.9951 (+5.8%) | 0.3568 (+2.5%) |
| MSMP+ model words (benchmark) | 0.9086 (+0.0%) | 0.0011 (+0.0%) | 0.0022 (+0.0%) | 0.9410 (+0.0%) | 0.3482 (+0.0%) |

MSM on all pairs (this protocol): F1 = 0.356 (sd over bootstraps 0.048); reported in the papers (their protocol): 0.525

## Pre-registered tests (one-sided Wilcoxon signed-rank, paired over bootstraps, alpha 0.05)

- H1 (area under the F1 curve: attr_mw > benchmark): mean 0.357 vs 0.348; attr_mw higher in 15/20 bootstraps; W+ = 191.0, n = 20, p = 0.0002928 (exact) -> significant
- H2 (F1 at 5%: attr_mw > MSM on all pairs): mean 0.364 vs 0.356; attr_mw higher in 13/20 bootstraps; W+ = 148.0, n = 20, p = 0.05699 (exact) -> not significant
