# Issue 32 crop diagnosis

Frozen D, gallery, and projections unchanged. Production ranking unchanged.

Holdout screenshots: 75.
Current D Recall@10: 0.333.
Full-frame D Recall@10: 0.293.
Oracle-region D Recall@10: 0.653.

## Case counts

- retrieval_failure: 1
- crop_or_extraction_gap: 25
- screenshot_top10: 25
- screenshot_retrieval_gap: 24

## Mechanism

Current crop proposals do not isolate the product. On these tall shop screenshots the only extra crop is a near-full page panel. Original catalog views retrieve 74 of 75 models in Top-10 after self-exclusion. Of the 49 screenshot misses whose original view is Top-10, 25 recover when the best product region is scored and 24 still miss. Full-frame scoring is worse than the current crop path and loses WATI Top-10 hits.

## WATI

Current D Recall@10: 0.623.
Full-frame D Recall@10: 0.508.
Full-frame gains vs current: 0. Losses: 7.

