# Issue 28 prerequisite

Independent validation identity coverage is insufficient. Weight selection has not started.

## What was checked

Pinned validation ids: 238. Pinned holdout ids: 264. Current catalog manifest: `fbe934091c1d20e1`. Recognition dataset manifest: `bc8d412872f6fe3f`.

After Girls exclusion, 237 validation models remain eligible. Reserved id `46407.B` (2598) is Girls and stays out of the cohort. Validation and holdout share no model ids.

All 237 eligible validation models have a ground-truth model id, category, toe shape, and catalog views `main` and `side`. Categories: Ballerinas 140, Loafers 55, Shoes 19, Boots 11, Heels 11, Sandals 1. Toe shapes: pointed 115, round 107, square 15.

## Identity queries

The four-view baseline scored 322 identity queries: 19 historical customer images and 303 shop screenshots.

None of those queries belong to a pinned validation model.

| Source | Train | Holdout | Validation | Excluded now |
| --- | ---: | ---: | ---: | ---: |
| Historical | 14 | 5 | 0 | 0 |
| Screenshot | 201 | 75 | 0 | 27 |

The dataset already contains 238 screenshot rows for the validation models. Each row is `counts_as_identity=false` with `unavailable_reason=no_shop_page`, and none has an image path.

A shop recheck on 19 December 2026 queried all 238 validation SKUs on `prettyballerinas.co.il`, by search and by SKU. Result: 238 unavailable, 0 ready, 0 errors.

The 19 confirmed historical labels also contain no validation model.

## What cannot stand in

Catalog packshot self-matches are structural checks, not identity queries. The current catalog query set is holdout-only.

Standalone category and toe classification queries from cycle 1 measure label retrieval, not exact-model identity.

Holdout identity queries stay reserved for the final paired evaluation. Historical customer images stay reserved as a final diagnostic. Train identity queries are not an independent validation set.

## Stop

Cycle 1 configurations A–D were not run. No weights were selected. No projection was retrained. Production ranking, the index, CRM, and the GPT verifier were left unchanged.

Review is needed before any weight selection, because the pinned validation models have no independent identity images in the current sources.
