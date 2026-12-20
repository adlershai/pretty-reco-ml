# Issue 31 acceptance evaluation

Frozen D: SigLIP 0.70, category 0.15, toe 0.15. No weight tuning.
Holdout shop screenshots are the controlled generalization test.
Independently confirmed WATI images are the primary real-world test.

Holdout screenshots: 75.
Confirmed WATI labels: 62. Scored WATI queries: 61.
Original 19 historical overlap: 19. Missing: [].
WATI projection-training models: 34. Unseen: 27.
Same-label duplicate image groups: 5. Indexed-hash duplicates: 0.

Not in catalog:
- event 2985: `53602_001`

Runtime 70.524s. Gallery 2728 models, 7899 images.

## Holdout screenshots

| Config | Queries | Recall@1 | Recall@5 | Recall@10 | MRR | Gains vs A | Losses vs A |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 75 | 0.107 | 0.253 | 0.320 | 0.175 |  |  |
| D | 75 | 0.107 | 0.280 | 0.333 | 0.190 | 5 | 4 |

D gains entering Top-10: `51839_010` rank 34 to 2, `54101_002` rank 14 to 6, `50322_084` rank 16 to 3, `53820_002` rank 18 to 7, `53162_002` rank 18 to 4.

D losses leaving Top-10: `49166_013` rank 4 to 728, `49612_001` rank 7 to 46, `54042_001` rank 1 to 50, `53820_001` rank 10 to 14.

## WATI confirmed images

| Config | Queries | Recall@1 | Recall@5 | Recall@10 | MRR | Gains vs A | Losses vs A |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 61 | 0.426 | 0.574 | 0.705 | 0.505 |  |  |
| D | 61 | 0.443 | 0.590 | 0.623 | 0.502 | 0 | 5 |

D losses leaving Top-10: `35663.PO` rank 6 to 13, `35663.PO` rank 6 to 13, `52800_008` rank 7 to 437, `52800_008` rank 4 to 476, `51591_017` rank 4 to 36.

## WATI projection-training models

| Config | Queries | Recall@1 | Recall@5 | Recall@10 | MRR | Gains vs A | Losses vs A |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 34 | 0.324 | 0.559 | 0.735 | 0.437 |  |  |
| D | 34 | 0.382 | 0.559 | 0.588 | 0.454 | 0 | 5 |

D losses leaving Top-10: `35663.PO` rank 6 to 13, `35663.PO` rank 6 to 13, `52800_008` rank 7 to 437, `52800_008` rank 4 to 476, `51591_017` rank 4 to 36.

## WATI unseen models

| Config | Queries | Recall@1 | Recall@5 | Recall@10 | MRR | Gains vs A | Losses vs A |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 27 | 0.556 | 0.593 | 0.667 | 0.591 |  |  |
| D | 27 | 0.519 | 0.630 | 0.667 | 0.562 | 0 | 0 |

## Original 19 historical queries

| Config | Queries | Recall@1 | Recall@5 | Recall@10 | MRR | Gains vs A | Losses vs A |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 19 | 0.526 | 0.737 | 0.895 | 0.638 |  |  |
| D | 19 | 0.737 | 0.895 | 0.895 | 0.791 | 0 | 0 |

## WATI unique images

| Config | Queries | Recall@1 | Recall@5 | Recall@10 | MRR | Gains vs A | Losses vs A |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 56 | 0.464 | 0.607 | 0.714 | 0.535 |  |  |
| D | 56 | 0.446 | 0.607 | 0.643 | 0.509 | 0 | 4 |

D losses leaving Top-10: `35663.PO` rank 6 to 13, `52800_008` rank 7 to 437, `52800_008` rank 4 to 476, `51591_017` rank 4 to 36.

## WATI customer photos

| Config | Queries | Recall@1 | Recall@5 | Recall@10 | MRR | Gains vs A | Losses vs A |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 7 | 0.143 | 0.143 | 0.286 | 0.174 |  |  |
| D | 7 | 0.143 | 0.143 | 0.286 | 0.179 | 0 | 0 |

## WATI website screenshots

| Config | Queries | Recall@1 | Recall@5 | Recall@10 | MRR | Gains vs A | Losses vs A |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 16 | 0.875 | 0.938 | 1.000 | 0.915 |  |  |
| D | 16 | 0.688 | 0.938 | 1.000 | 0.777 | 0 | 0 |

## Limits

The current independently confirmed WATI set is smaller than the approximate 80 named in the issue.
Event 2985 is labeled `53602_001`, which is not in the catalog, and was not scored.
Five same-label duplicate image pairs remain in the event-level WATI totals.
Events 1771 and 1772 are damaged-shoe photos of `52800_008` and account for two of the D Top-10 losses.
Config A matched the existing SigLIP top-10 ranking on every holdout query that returned candidates.
One WATI query swapped two punctuation-equivalent `35663` codes inside the A top-10.
Weights were not changed after these scores. Production ranking is unchanged.

## Review closure

Holdout screenshot review: `holdout_review.html`.
Original-view diagnostic: `original_view_review.html`.

Coverage by view: Main 75/75, Side 75/75, Perspective 75/75, Detail 75/75, On-feet 73/75, Inspiration 14/75.

With the identical reference present, every indexed original view ranked the correct model first. After self-exclusion, Top-10 counts were Main 67/75, Side 73/75, Perspective 71/75, and Detail 70/75. On-feet Top-10 was 63/73. Inspiration Top-10 was 6/14.

Issue 31 is closed. Frozen D is retained. No additional training or weight tuning. Production ranking stays the current SigLIP model. The original-versus-screenshot gap is issue 32.

