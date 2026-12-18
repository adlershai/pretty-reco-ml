## Notes from the collection rerun

The first comment used the Dropbox masters. Those are 1024×1024 files. The stored embeddings were made from the 1000×1024 JPEGs on `media.adler.co.il`. This rerun uses those CDN files for the 88 ballerinas in the current collection. The production index was not changed. Search stayed inside those 88 models.

Result files: https://gist.github.com/adlershai/e68e3e6c14d3e6374fa6d419c4c76f47

- `report.json` — metrics
- `results.jsonl` — every query, with rank and top 10
- `manifest.jsonl` — file to model
- `cdn_fetch.jsonl` — main, perspective, side, detail downloads
- `cdn_fetch_extra.jsonl` — on-feet and inspiration downloads
- `reference.json` — the 264 stored views in the frozen index

### Same file as the embedding

242 of the 264 stored views are the same bytes as the CDN file today. Re-encoding those scores cosine 1.0 and ranks the model first every time. That is every main, every side, and 66 perspective photos.

The other 22 are perspective files the CDN replaced after the embedding was saved. Eight of them miss rank 1. `40724.R` misses the top 10. Its main and side files are `40724.R.jpg` and match the stored embedding. Its perspective and detail exist only as `40724_R_pers.jpg` and `40724_R_det.jpg`, and those bytes are not the stored perspective embedding.

| Run | View | Eligible | Recall@1 | Recall@10 |
| --- | --- | ---: | ---: | ---: |
| Same view | main | 88 | 1.00 | 1.00 |
| Same view | side | 88 | 1.00 | 1.00 |
| Same view | perspective | 88 | 0.91 | 0.99 |
| Other views only | main | 88 | 0.19 | 0.76 |
| Other views only | perspective | 88 | 0.40 | 0.94 |
| Other views only | side | 88 | 0.35 | 0.78 |
| Not in the index | detail | 88 | 0.83 | 0.99 |
| Not in the index | on-feet | 88 | 0.57 | 0.99 |
| Not in the index | inspiration | 10 | 0.30 | 0.80 |

Customer-image cropping did not change any rank. On-feet exists for all 88 models. Inspiration exists for 10: `52797_004`, `53993_003`, `53073_005`, `53480_003`, `53749_001`, `54158_001`, `51604_002`, `49872_009`, `52566_009`, `53483_003`.

On-feet is first for 50 of 88. Of the 38 misses, 34 are led by the stored perspective photo of `53480_003`. That perspective file is one of the 22 replaced on the CDN, so the vector in the index is the older file.

### Product-page crop

An average shop screenshot is a large on-feet hero with a row of smaller catalog photos under it. The cropper only keeps a pale studio region when it is at least 12% of the screenshot. On the example page the candidates were the whole screenshot and one blob covering the lower-left thumbnails stacked together. Each gallery tile is just under 12%, so the clean side packshot is never offered on its own. The 12% rule exists so a tiny shoe inside an order table is not treated as the product. On a product page it removes the photos that look like the stored main, perspective, and side shots.

The change that matches that page is to propose each gallery tile on its own, even under 12%, and let the catalog score choose among the hero and those tiles.
