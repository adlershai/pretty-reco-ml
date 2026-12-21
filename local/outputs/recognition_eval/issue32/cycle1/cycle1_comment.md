## Cycle 1: hero crop, or first product tile when the hero is lifestyle

Frozen D, gallery, projections, and production ranking are unchanged. This cycle scores only the selected image. Combined ranking, contrast restoration, retraining, and weight changes were not run. Production `/match/image` is unchanged.

Rule used on the 75 holdout screenshots:

- Extract the hero.
- If the hero is not lifestyle, use the hero.
- If the hero is lifestyle, use the first available non-lifestyle product tile.
- Lifestyle check: hero `corner_std > 4` with 80px corners; tile `corner_std > 4` with 40px corners.
- Empty tile if `(luma < 254).mean() < 0.2`.
- Other inputs, including WATI, keep existing `match_image` preprocessing.

Fixed layout and this lifestyle check are validated on these 75 mobile shop screenshots only. They are not yet validated on arbitrary customer screenshots.

### Holdout frozen D

| Path | Recall@1 | Recall@5 | Recall@10 |
|---|---|---|---|
| Current crop | 0.107 (8/75) | 0.280 (21/75) | 0.333 (25/75) |
| Revised crop | 0.253 (19/75) | 0.520 (39/75) | 0.587 (44/75) |

Paired Top-10: **20 gains**, **1 loss**. Remaining Top-10 misses: 31.

Product heroes: 66. Lifestyle heroes: 9. No suitable tile: **0**. Layout failures: 0.

Baseline ranks match issue 31 and the issue 32 diagnosis. Gallery is still 7899 images and 2728 models, with no onfeet indexed.

### Gains

- `49166_013`: 728 → 3
- `52010_006`: 48 → 10
- `52207_005`: 147 → 1
- `53073_006`: 780 → 10
- `54101_003`: 17 → 3
- `54158_002`: 940 → 2
- `52792_006`: 383 → 2
- `53483_004`: 234 → 3
- `53603_001`: 971 → 2
- `53429_004`: 144 → 1
- `53803_003`: 690 → 1
- `53886_001`: 65 → 2
- `49872_009`: 708 → 7
- `53153_003`: 305 → 9
- `49610_A`: 24 → 1
- `49612_001`: 46 → 1
- `53820_001`: 14 → 1
- `45554_007`: 51 → 2
- `53162_001`: 259 → 5
- `53483_005`: 842 → 1

### Losses

- `50322_084`: 3 → 26. Product hero. Isolating the faded shop hero dropped a current Top-10 hit outside Top-10.

### Lifestyle heroes

All 9 lifestyle pages had a first non-lifestyle product tile.

| Model | Selected tile | Current rank | Revised rank |
|---|---|---|---|
| `54158_001` | top-left | 2160 | 337 |
| `49872_009` | top-left | 708 | **7** |
| `53682_004` | top-left | 1403 | 52 |
| `53955_002` | top-left | 3 | **2** |
| `49610_001` | top-right | **1** | **6** |
| `49612_001` | top-right | 46 | **1** |
| `53738_001` | top-left | **1** | **1** |
| `53820_001` | top-left | 14 | **1** |
| `53162_001` | top-left | 259 | **5** |

`54158_001` and `53682_004` improve and still miss Top-10. `49610_001` stays inside Top-10 at rank 6.

### WATI

Existing `match_image` preprocessing. 61 queries. Current D Recall@10 **0.623**. Rank mismatches vs issue 31 and the issue 32 diagnosis: none.

### Review files

- `evaluation/issue32_crop_cycle1.py`
- `local/outputs/recognition_eval/issue32/cycle1/cycle1.md`
- `local/outputs/recognition_eval/issue32/cycle1/cycle1.json`
- `local/outputs/recognition_eval/issue32/cycle1/cycle1.html`
- `local/outputs/recognition_eval/issue32/cycle1/holdout_cycle1.jsonl`
- `local/outputs/recognition_eval/issue32/cycle1/wati_cycle1.jsonl`

Crop JPEGs stay local. No production deployment before review.
