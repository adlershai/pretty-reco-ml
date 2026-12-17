## Detail views added to the test index

The same 88 collection models, still using the CDN JPEGs. Each model’s `_det.jpg` was encoded with the frozen SigLIP model and added to this test’s reference index (88 new vectors, 352 reference rows). The live catalog was not written.

Same-view search of a detail file is perfect: cosine 1.0, Recall@1 1.00. Cropping still does not change any rank. The eight stale perspective misses are unchanged.

Recall@1 / Recall@10. The first column is the previous run, where detail was not in the index.

| Query | Detail not indexed | Detail indexed |
| --- | ---: | ---: |
| Front, own front hidden | 0.19 / 0.76 | 0.35 / 0.92 |
| Side, own side hidden | 0.35 / 0.78 | 0.36 / 0.85 |
| Perspective, own perspective hidden | 0.40 / 0.94 | 0.40 / 0.94 |
| Detail, own detail hidden | — | 0.41 / 0.86 |
| On-feet (88) | 0.57 / 0.99 | 0.66 / 1.00 |
| Inspiration (10) | 0.30 / 0.80 | 0.50 / 0.80 |

A front photo with its own front embedding hidden now ranks the right model first 31 times out of 88, and inside the top 10 for 81. On-feet is first for 58 of 88 and inside the top 10 for all 88.

Result files: https://gist.github.com/adlershai/836ba93c56940402e2943bfb50d59e35

- `report.json` — metrics
- `results.jsonl` — every query, with rank and top 10
- `manifest.jsonl` — file to model
- `cdn_fetch.jsonl` — downloads
- `reference.json` — the 352 stored views in the frozen index
- `det_embeddings.json` — the 88 added detail rows
- `det_embeddings_vectors.jsonl` — the detail vectors
