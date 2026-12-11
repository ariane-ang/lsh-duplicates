# MSMP+ signature length, n = 720 vs about 50% of the vocabulary (test seeds)

Fixed-budget values are count-based estimates (fixed_budget.py); '-' if a bootstrap's curve does not reach the budget.

## frozen pipeline

| n | bootstraps | PC @0.1% | F1 @0.1% | PC @5% | F1 @5% | AUC F1 | AUC higher than n = 720 / lower | p (higher) | p (lower) |
|---|---|---|---|---|---|---|---|---|---|
| 720 (used) | 20 | 0.047 | 0.032 (20) | 0.563 | 0.446 (20) | 0.5316 | | |  |
| about 50% of test vocabulary (630-720) | 20 | 0.040 | 0.025 (20) | 0.499 | 0.395 (20) | 0.5249 | 5 / 14 | 0.982 | 0.020 |
| about 50% of whole vocabulary (1440) | 20 | 0.037 | 0.025 (20) | 0.563 | 0.435 (20) | 0.5309 | 8 / 12 | 0.608 | 0.406 |

## replication pipeline

| n | bootstraps | PC @0.1% | F1 @0.1% | PC @5% | F1 @5% | AUC F1 | AUC higher than n = 720 / lower | p (higher) | p (lower) |
|---|---|---|---|---|---|---|---|---|---|
| 720 (used) | 20 | 0.047 | 0.024 (20) | 0.563 | 0.307 (20) | 0.3728 | | |  |
| about 50% of test vocabulary (630-720) | 20 | 0.040 | 0.021 (20) | 0.499 | 0.284 (20) | 0.3706 | 5 / 14 | 0.952 | 0.052 |
| about 50% of whole vocabulary (1440) | 20 | 0.037 | 0.021 (20) | 0.563 | 0.317 (20) | 0.3754 | 12 / 8 | 0.123 | 0.885 |
