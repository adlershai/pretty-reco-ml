## Diagnosis, crop probes, and conclusions

Frozen D, gallery, projections, and production ranking are unchanged. This is diagnosis plus small crop probes. The full 75-query revised-crop cycle has not been run yet.

Crop selection lives in **pretty-reco-ml**, not crm-api. Reco `embeddings.isolate.propose_crops` and `embeddings.match_image` choose the crop. CRM API only posts the image to reco `POST /match/image` and reads back `preprocessing.crop`.

### Holdout images

The 75 holdout queries are mobile shop screenshots of prettyballerinas.co.il product pages. Capture used an iPhone user agent, viewport 390×844, scale 2. Every screenshot is **780×1688**.

Catalog packshots used by recognition are the app files on `media.adler.co.il`, **1000×1024**. The shoe fills that square. The screenshot is a whole phone page: black header, breadcrumb, hero, gallery tiles, name, price.

On these pages the layout is fixed:

- Hero: `[62, 200, 719, 856]`
- Gallery block: `[75, 890, 704, 1440]`
- Tiles: top-left `[75, 890, 376, 1190]`, top-right `[400, 890, 704, 1190]`, bottom-left `[75, 1238, 376, 1440]`, bottom-right `[400, 1238, 704, 1440]`

### Current crop diagnosis

Current `match_image` crop on these tall screenshots keeps the full frame or a near-full page panel. It does not isolate the product.

Holdout frozen D:

| Path | Recall@1 | Recall@5 | Recall@10 |
|---|---|---|---|
| Current crop | 0.107 | 0.280 | 0.333 |
| Full frame | 0.093 | 0.213 | 0.293 |
| Oracle best product region | 0.360 | 0.547 | 0.653 |

Case counts: screenshot Top-10 25, crop/extraction gap 25, screenshot retrieval gap 24, retrieval failure 1 (`49166_008`).

Original catalog views retrieve 74 of 75 models in Top-10 after self-exclusion. Of the 49 screenshot misses whose original view is Top-10, 25 recover when the best product region is scored and 24 still miss.

WATI stays a separate cohort. Current D Recall@10 0.623. Full-frame Recall@10 0.508, with 0 gains and 7 losses. WATI should keep the current crop path.

Of the 25 crop-gap misses, 13 recovered from a hero region and 12 recovered from a gallery region.

### Probe 1: isolate the hero on 3 failed screenshots

Hero box `[62, 200, 719, 856]`. Frozen D.

| Model | Current rank | Hero rank |
|---|---|---|
| `49166_013` | 728 | **3** |
| `52207_005` | 147 | **1** |
| `54158_001` | 2160 | 480 |

The first two heroes are faded product photos. Isolating that square recovers them. `54158_001` has a lifestyle hero, so the hero crop still misses.

### Probe 2: hero plus the whole gallery block

Gallery block `[75, 890, 704, 1440]`. Best of the two crops.

| Model | Current | Hero | Gallery block | Best of two |
|---|---|---|---|---|
| `49166_013` | 728 | **3** | 12 | **3** |
| `52207_005` | 147 | **1** | 42 | **1** |
| `54158_001` | 2160 | 480 | 19 | 19 |

The gallery block is weaker than a single product tile because it mixes several tiles, including on-feet photos. `54158_001` improves to 19 and stays outside Top-10.

### Probe 3: one gallery tile at a time

| Model | Best single tile | Rank | Tile content |
|---|---|---|---|
| `49166_013` | top-left | **6** | side view |
| `52207_005` | top-left | **1** | side view |
| `54158_001` | top-right | 11 | pair of shoes |

A single product tile can recover a miss. It is not reliable as the only crop. On-feet and tight detail tiles are weaker. `52207_005` on-feet tile ranked 156. `54158_001` other tiles ranked 337, 400, and 326.

When the hero is already a product photo, the tiles are the same faded shop pictures. Hero ranks 3 and 1 beat or match the best tile. When the hero is lifestyle, the tiles are the product photos.

### Probe 4: detect lifestyle from the background

On these shop screenshots, product heroes sit on a pale flat background. Lifestyle heroes show a room, balcony, street, or a person.

Corner variation on the 75 heroes:

- 66 product heroes: at most 3.1
- 9 lifestyle or on-feet heroes: at least 5.2

The 9: `54158_001`, `49872_009`, `53682_004`, `53955_002`, `49610_001`, `49612_001`, `53738_001`, `53820_001`, `53162_001`.

The same check works on gallery tiles. Product tiles stay pale. An on-feet tile with a real scene still flags: `49612_001` top-left 14.9, `49610_001` top-left 11.3.

This is a shop-screenshot rule. Catalog packshots are monochrome. Some catalog on-feet photos have a textured wall or floor.

### Lifestyle pages: keep the hero and add product tiles

Current full-page crop is already Top-10 on 3 of the 9 lifestyle-hero pages: `49610_001` rank 1, `53738_001` rank 1, `53955_002` rank 3. Dropping the hero would lose those.

Tiles matter on the misses. Oracle gallery regions: `54158_001` 2160 → 3, `49612_001` 46 → 1, `53820_001` 14 → 1, `53162_001` 259 → 1. Two lifestyle pages still miss even with the best region: `49872_009` oracle 30, `53682_004` oracle 40.

### Conclusions

1. The holdout gap is screenshot extraction. Catalog originals already retrieve.
2. Current crop keeps almost the whole mobile page.
3. If the hero is a product photo, isolate the hero.
4. If the hero is lifestyle, keep the hero and also score each product tile. Skip lifestyle/on-feet tiles. Keep the best rank.
5. Scoring the whole gallery block as one image is weaker than scoring tiles separately.
6. Cropping isolates the shoe. It does not restore catalog contrast. Heroes and tiles are still faded shop photos.
7. WATI and non-screenshot inputs should keep the current crop path.
8. Next evaluation step: run this crop rule on all 75 holdout screenshots with frozen D, report Recall@1/5/10 and paired gains/losses, and check WATI for regressions. No production change before review.
