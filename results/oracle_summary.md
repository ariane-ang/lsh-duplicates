# Honest (held-out) vs ORACLE (MSM parameters chosen on the test set; hindsight, optimistic)

Test seeds 0-19. F1 at 0.1% / 5%: per bootstrap, interpolated between measured settings. AUC of F1 with MSM all pairs as endpoint.

## Our replications (our cleaning)

| Run | honest F1 @0.1% | honest F1 @5% | honest AUC | ORACLE F1 @0.1% | ORACLE F1 @5% | ORACLE AUC |
|---|---|---|---|---|---|---|
| MSM all pairs | | 0.389 | | | 0.412 | |
| msmp | 0.373 | 0.385 | 0.387 | 0.400 | 0.431 | 0.415 |
| msmp_plus | 0.024 | 0.307 | 0.373 | 0.047 | 0.371 | 0.406 |

ORACLE AUC msmp vs msmp_plus: 0.415 vs 0.406 (msmp higher in 19/20)

## Controlled, MSM with IDF (frozen)

| Run | honest F1 @0.1% | honest F1 @5% | honest AUC | ORACLE F1 @0.1% | ORACLE F1 @5% | ORACLE AUC |
|---|---|---|---|---|---|---|
| MSM all pairs | | 0.542 | | | 0.606 | |
| attr_mw | 0.473 | 0.553 | 0.543 | 0.502 | 0.611 | 0.607 |
| msmp_plus | 0.032 | 0.446 | 0.532 | 0.048 | 0.476 | 0.584 |

ORACLE H1 (AUC attr_mw > msmp_plus): 0.607 vs 0.584, higher in 20/20, p = 9.5e-07
ORACLE H2 (attr_mw @5% > MSM all pairs): 0.611 vs 0.606, higher in 14/20, p = 0.045

## Controlled, TMWM without IDF

| Run | honest F1 @0.1% | honest F1 @5% | honest AUC | ORACLE F1 @0.1% | ORACLE F1 @5% | ORACLE AUC |
|---|---|---|---|---|---|---|
| MSM all pairs | | 0.365 | | | 0.387 | |
| attr_mw | 0.424 | 0.374 | 0.367 | 0.455 | 0.402 | 0.391 |
| msmp_plus | 0.028 | 0.314 | 0.359 | 0.047 | 0.352 | 0.386 |

ORACLE H1 (AUC attr_mw > msmp_plus): 0.391 vs 0.386, higher in 16/20, p = 0.0042
ORACLE H2 (attr_mw @5% > MSM all pairs): 0.402 vs 0.387, higher in 19/20, p = 4.8e-06
