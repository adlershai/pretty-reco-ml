## Winter 2026 packshot diagnostic

Restricted index only. Production index and stored embeddings were not changed. All 304 files were enumerated (76 models × main/pers/side/det). Det is not in the reference index (0 det rows).

Two filename codes match two database models each, and both ids already have main/pers/side embeddings, so they were left unscored:

- `37725_C` is model 1414 and `37725.C` is model 24
- `40724_R` is model 1451 and `40724.R` is model 27

The frozen reference is the other 74 models, 222 stored views. Every one of those 222 file hashes differs from the stored `image_hash`. Exact-view cosine of a re-encode is median 0.990 (min 0.710, max 0.997); 106 views are below 0.99. These Dropbox files are not the bytes that were embedded.

Crop selection used only this restricted index. Run B removed the query view and any stored row with the same image hash before cropping. Preprocessing produced the same rank as direct encoding on every query.

Eligible queries: 74 per view.

| Run | View | Recall@1 | Recall@10 | MRR | Rank misses |
| --- | --- | ---: | ---: | ---: | ---: |
| A direct | main | 1.00 | 1.00 | 1.00 | 0 |
| A direct | side | 1.00 | 1.00 | 1.00 | 0 |
| A direct | pers | 0.946 | 1.00 | 0.964 | 4 |
| B direct, other views only | main | 0.135 | 0.743 | 0.310 | 64 |
| B direct, other views only | pers | 0.365 | 0.932 | 0.572 | 47 |
| B direct, other views only | side | 0.338 | 0.797 | 0.503 | 49 |
| det, not indexed | det | 0.878 | 1.00 | 0.920 | 9 |

A-preprocess matches A-direct. B-preprocess matches B-direct. Det-preprocess matches det-direct.

Same-view self retrieval is intact for main and side. The four pers misses are files that do not match their stored pers vector (cosine 0.799–0.873); another model's pers view ranks first:

- `53073_005` rank 3, first hit `53603_004`
- `53480_004` rank 3, first hit `53481_002`
- `53480_005` rank 7, first hit `53481_005`
- `53771_001` rank 2, first hit `53483_004`

Cross-view retrieval is the weak result, especially a main packshot searched without its own main view (Recall@1 13.5%). No website screenshots and no full-catalog search were added in this run.
