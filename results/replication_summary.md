# Our replications of MSM, MSMP and MSMP+ (test seeds)

## Cleaning: paper (20 bootstraps)

MSM on all pairs: test F1 0.260 (sd 0.045); papers-style in-sample F1 0.339

ORACLE / hindsight (grid point chosen on the test set itself, NOT an honest result): MSM all pairs 0.330

| Run | test F1 @0.1% | test F1 @5% | test AUC F1 | in-sample F1 @5% (papers-style) | ORACLE F1 @0.1% / @5% (hindsight) |
|---|---|---|---|---|---|
| msmp | 0.163 | 0.303 | 0.2670 | 0.367 | 0.192 / 0.357 |
| msmp_plus | 0.008 | 0.250 | 0.2490 | 0.313 | 0.020 / 0.313 |

## Cleaning: ours (20 bootstraps)

MSM on all pairs: test F1 0.389 (sd 0.048); papers-style in-sample F1 0.437

ORACLE / hindsight (grid point chosen on the test set itself, NOT an honest result): MSM all pairs 0.412

| Run | test F1 @0.1% | test F1 @5% | test AUC F1 | in-sample F1 @5% (papers-style) | ORACLE F1 @0.1% / @5% (hindsight) |
|---|---|---|---|---|---|
| msmp | 0.371 | 0.385 | 0.3874 | 0.424 | 0.400 / 0.432 |
| msmp_plus | 0.023 | 0.303 | 0.3728 | 0.362 | 0.046 / 0.369 |
