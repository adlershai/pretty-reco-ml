# Issue 28 cycle 1

Frozen validation on-feet queries: 157. Uncovered eligible validation models: 80.
On-feet stayed out of the gallery. Holdout and historical queries were not scored.

## Freeze checks

All 157 query files are JPEGs whose filenames name the validation model. None of the query hashes match an indexed `main`, `side`, `pers`, or `det` hash.

`40724.W` (2494) and `40724_W` (1828) are distinct catalog models. The query file is `40724.W_onfeet.jpg`, and that image matches the beige `40724.W` packshots. The underscore model has its own on-feet file.

Query coverage: Ballerinas 99, Loafers 25, Shoes 18, Boots 11, Heels 3, Sandals 1. Toe shapes: round 81, pointed 63, square 13.

## Results

Runtime 66.7s. Gallery 2728 models, 7899 images. Config A matched the existing SigLIP top-10 ranking on all 157 queries.

| Config | Recall@1 | Recall@5 | Recall@10 | MRR | Gains vs A | Losses vs A |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A 1.00 / 0 / 0 | 0.433 | 0.592 | 0.720 | 0.522 |  |  |
| B 0.85 / 0.15 / 0 | 0.497 | 0.694 | 0.790 | 0.590 | 15 | 4 |
| C 0.85 / 0 / 0.15 | 0.459 | 0.682 | 0.822 | 0.567 | 17 | 1 |
| D 0.70 / 0.15 / 0.15 | 0.497 | 0.764 | 0.873 | 0.624 | 25 | 1 |

D is selected. Recall@10 rose from 113/157 to 137/157.

D gains entering Top-10: `37190.AWC`, `37190.AXG`, `37190.AXQ`, `37196.K`, `37725.CI`, `38165.EU`, `38165.GX`, `40724_AC`, `42770.R`, `42770.T`, `43282.BX`, `43282_CG`, `43373.E`, `43373.F`, `44227.Y`, `45029.P`, `45470.C`, `45763.A`, `46454.V`, `47004.W`, `47004.Y`, `47009.I`, `47367.B`, `47367.J`, `47470.A`.

D loss leaving Top-10: `46557.J`, rank 6 to 19.

## Breakdowns

Recall@10 by category, A then D: Ballerinas 0.657 to 0.808 (99), Boots 0.818 to 1.000 (11), Heels 0.333 to 1.000 (3), Loafers 0.800 to 1.000 (25), Sandals 0.000 to 0.000 (1), Shoes 1.000 to 1.000 (18).

Recall@10 by toe, A then D: pointed 0.746 to 0.889 (63), round 0.704 to 0.864 (81), square 0.692 to 0.846 (13).

Heels and Sandals counts are too small for a category conclusion. Sandals remained outside Top-10.

## Limits

These validation queries are catalog on-feet photos. The later holdout set is shop screenshots, and the historical set is customer images. Cycle 1 does not show whether the D gain transfers to those sources.

Girls and Accessories stay in the gallery and receive the same per-view scores. They were not used to train the projections.

Selected weights are frozen as D. Holdout and historical evaluation have not been run.
