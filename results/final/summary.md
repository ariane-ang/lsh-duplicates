# Final evaluation (20 bootstraps, test sets)

## Values at 0.1% of comparisons

| Run | PC | PQ | F1* | F1_perfect | F1 |
|---|---|---|---|---|---|
| attr_mw (new method) | 0.487 | 0.152 | 0.229 | 0.652 | 0.471 |
| MSMP+ model words (benchmark) | 0.046 | 0.015 | 0.022 | 0.087 | 0.031 |
| attr (ablation: no title model words) | - | - | - | - | - |
| attr_words (robustness: all title words) | 0.246 | 0.076 | 0.115 | 0.391 | 0.290 |

## Values at 5% of comparisons

| Run | PC | PQ | F1* | F1_perfect | F1 |
|---|---|---|---|---|---|
| attr_mw (new method) | 0.968 | 0.008 | 0.015 | 0.984 | 0.554 |
| MSMP+ model words (benchmark) | 0.555 | 0.004 | 0.007 | 0.705 | 0.444 |
| attr (ablation: no title model words) | 0.961 | 0.006 | 0.012 | 0.980 | 0.549 |
| attr_words (robustness: all title words) | 0.869 | 0.007 | 0.013 | 0.927 | 0.549 |

## Area under the curve (fraction 0-1) and improvement vs the benchmark

| Run | AUC PC | AUC PQ | AUC F1* | AUC F1_perfect | AUC F1 |
|---|---|---|---|---|---|
| attr_mw (new method) | 0.9912 (+9.1%) | 0.0022 (+90.2%) | 0.0041 (+83.2%) | 0.9951 (+5.8%) | 0.5430 (+2.2%) |
| MSMP+ model words (benchmark) | 0.9086 (+0.0%) | 0.0011 (+0.0%) | 0.0022 (+0.0%) | 0.9410 (+0.0%) | 0.5314 (+0.0%) |
| attr (ablation: no title model words) | 0.9898 (+8.9%) | 0.0018 (+56.8%) | 0.0036 (+62.4%) | 0.9940 (+5.6%) | 0.5417 (+1.9%) |
| attr_words (robustness: all title words) | 0.9770 (+7.5%) | 0.0018 (+56.8%) | 0.0034 (+53.7%) | 0.9865 (+4.8%) | 0.5422 (+2.0%) |

MSM on all pairs (this protocol): F1 = 0.542 (sd over bootstraps 0.064); reported in the papers (their protocol): 0.525

## Pre-registered tests (one-sided Wilcoxon signed-rank, paired over bootstraps, alpha 0.05)

- H1 (area under the F1 curve: attr_mw > benchmark): mean 0.543 vs 0.532; attr_mw higher in 17/20 bootstraps; W+ = 182.0, n = 20, p = 0.001356 (exact) -> significant
- H2 (F1 at 5%: attr_mw > MSM on all pairs): mean 0.553 vs 0.542; attr_mw higher in 14/20 bootstraps; W+ = 161.0, n = 20, p = 0.01812 (exact) -> significant
