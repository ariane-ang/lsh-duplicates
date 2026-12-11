# Final evaluation (20 bootstraps, test sets)

## Values at 0.1% of comparisons

| Run | PC | PQ | F1* | F1_perfect | F1 |
|---|---|---|---|---|---|
| attr_mw (our method) | 0.486 | 0.153 | 0.230 | 0.650 | 0.445 |
| MSMP+ model words (benchmark) | 0.048 | 0.015 | 0.022 | 0.091 | 0.025 |
| attr (ablation: no title model words) | - | - | - | - | - |
| attr_words (robustness: all title words) | 0.246 | 0.075 | 0.114 | 0.393 | 0.283 |

## Values at 5% of comparisons

| Run | PC | PQ | F1* | F1_perfect | F1 |
|---|---|---|---|---|---|
| attr_mw (our method) | 0.955 | 0.007 | 0.015 | 0.977 | 0.561 |
| MSMP+ model words (benchmark) | 0.517 | 0.003 | 0.007 | 0.674 | 0.409 |
| attr (ablation: no title model words) | 0.961 | 0.006 | 0.012 | 0.980 | 0.559 |
| attr_words (robustness: all title words) | 0.861 | 0.007 | 0.013 | 0.922 | 0.546 |

## Area under the curve (fraction 0-1) and improvement vs the benchmark

| Run | AUC PC | AUC PQ | AUC F1* | AUC F1_perfect | AUC F1 |
|---|---|---|---|---|---|
| attr_mw (our method) | 0.9904 (+9.2%) | 0.0021 (+89.8%) | 0.0040 (+83.6%) | 0.9947 (+5.9%) | 0.5634 (+4.6%) |
| MSMP+ model words (benchmark) | 0.9074 (+0.0%) | 0.0011 (+0.0%) | 0.0022 (+0.0%) | 0.9393 (+0.0%) | 0.5388 (+0.0%) |
| attr (ablation: no title model words) | 0.9886 (+9.0%) | 0.0018 (+59.4%) | 0.0036 (+66.1%) | 0.9934 (+5.8%) | 0.5593 (+3.8%) |
| attr_words (robustness: all title words) | 0.9746 (+7.4%) | 0.0018 (+58.2%) | 0.0034 (+56.1%) | 0.9850 (+4.9%) | 0.5601 (+4.0%) |

MSM on all pairs (this protocol): F1 = 0.562 (sd over bootstraps 0.046); reported in the papers (their protocol): 0.525

## Pre-registered tests (one-sided Wilcoxon signed-rank, paired over bootstraps, alpha 0.05)

- H1 (area under the F1 curve: attr_mw > benchmark): mean 0.563 vs 0.539; attr_mw higher in 20/20 bootstraps; W+ = 210.0, n = 20, p = 9.537e-07 (exact) -> significant
- H2 (F1 at 5%: attr_mw > MSM on all pairs): mean 0.561 vs 0.562; attr_mw higher in 12/20 bootstraps; W+ = 113.0, n = 20, p = 0.3921 (exact) -> not significant
