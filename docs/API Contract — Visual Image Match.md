# API Contract — Visual Image Match

## Endpoints

```http
POST /match/image
POST /match/image/decide
```

Header:

```http
Content-Type: application/json
X-API-Key: <RECO_API_KEY>
```

Production URL: `https://ai.adler-backend.com`. Callers send **image bytes** (base64). Python does not call OpenAI and does not fetch WATI or S3 URLs. The 768-d query vector is not returned.

pretty-crm-api owns `OPENAI_API_KEY` and `lib/openai.createResponse`. ML owns isolation, SigLIP retrieval, the verifier prompt/schema, and MATCH vs UNCERTAIN.

## Request (`POST /match/image`)

```json
{
  "image_base64": "<base64 or data:image/jpeg;base64,...>",
  "top": 10,
  "verify_top": 10
}
```

`top` is SigLIP retrieval size (default 10, max 50). `verify_top` is how many of those candidates CRM should send to the vision verifier (default 10, or env `MATCH_VERIFY_TOP`). Retrieval is raised to at least `verify_top`.

## Retrieval response

Footwear:

```json
{
  "status": "needs_verification",
  "match": null,
  "candidates": [{"model": "52792_006", "score": 0.85, "best_image_type": "side", "model_id": 2937}],
  "preprocessing": {
    "shoe_isolated": true,
    "crop": [8, 373, 937, 1325],
    "reason": "studio_panel",
    "image_size": [945, 2048],
    "crop_jpeg_base64": "<isolated crop jpeg>"
  },
  "verifier": {
    "requestType": "watiImageIdentity",
    "verify_top": 10,
    "jsonSchema": {},
    "prompt": [],
    "images": [{"slot": "customer", "kind": "crop"}]
  },
  "relevance": "footwear",
  "scores": {"footwear": 0.31, "irrelevant": 0.08},
  "embedding_model": "google/siglip-base-patch16-224"
}
```

`match` is null until `/match/image/decide`, except a hidden packshot code that passes the watermark thresholds. In that case `status` is `match`, `verifier` is null, and `watermark.accepted` is true.

New packshots carry the V2 watermark. Existing collections keep V1. The reader checks V2 first. If the image carries V2, the V2 read is used, and a failed or offline V2 read goes straight to image recognition. Otherwise the V1 reader runs as before, and a failed V1 read also goes to image recognition. Both readers decode against the full catalog before the online check. `watermark.version` is `v2`, `v1`, or `none`, and each read is logged with the decoded identity, confidence, acceptance, and fallback reason.

The decoder reads the hidden code against the full catalog. When that read fails, it scans the screenshot from the top for the pink packshot canvas and tries again on that crop (`watermark.target` is `pink_hero`).

Dot and underscore spellings of a code produce the same stamp. When several catalog codes share that stamp, they are treated as one model only if they have the same `model_id`. Otherwise the read is rejected with reason `ambiguous_stamp`.

When the watermark is weak, missing, ambiguous, or names a model that is not currently online, recognition continues. If the pink retry was selected as the watermark target, recognition uses that same crop, scored with frozen D. Otherwise shop screenshots use the hero, or the first non-lifestyle product tile, scored with frozen D. Other screenshots use the pink packshot crop when one was found, and otherwise keep the existing crop path. Recognition keeps its Top-10, then drops codes that are not currently online. The reply can contain 10 codes or fewer. If neither path produces an online code, `status` is `uncertain` and `candidates` is empty.

`watermark` records version, decoded identity, confidence, accept or fallback, and the reason. A V1 read also records score, gap, and character gap. `char_gap` is how much better the winner fits than its closest competitors on the characters where their codes differ. V1 thresholds default to score `0.40`, gap `0.003`, and character gap `0.02` (`WATERMARK_MIN_SCORE`, `WATERMARK_MIN_GAP`, `WATERMARK_MIN_CHAR_GAP`). A V2 read records `model_id`, `z`, and `margin`. V2 is accepted at z `6.0` and margin `0.15`, or jointly at z `6.5` when both copies support the same identity. A V2 image is recognized at z `5.5` even when the read is not accepted.

`match` is null until `/match/image/decide`. SigLIP cosine on `candidates` is retrieval similarity, not identity confidence.

When `image_kind` is `garbage`, `order`, or `delivery_notice`, `verifier` is null and `candidates` is empty. Garbage requires positive irrelevance: junk/garbage prompt score beats footwear by `GARBAGE_MARGIN` (0.05). A failed shoe-crop, low catalog similarity, or a scene label of garbage without that margin is not garbage. Inconclusive frames use `image_kind=unknown` with `unknown_fallback=true` and still run product retrieval + identity verification (`status=needs_verification` when candidates exist, otherwise `uncertain`). `image_kind` is `shoe` | `order` | `delivery_notice` | `garbage` | `unknown`.

Whole-image document intent (issues #4 and #7): strong order/delivery evidence (order terminology plus an extractable order number, or a delivery notice with a tracking number) wins even when a product thumbnail is visually identifiable. Weak cosine similarity to an “order” prompt must not steal an ordinary shoe photo. Visual catalog identity is not the final interpretation of an order document. The order number is the authoritative key; CRM looks up products and sizes in the DB.

Order:

```json
{
  "status": "order",
  "match": null,
  "candidates": [],
  "preprocessing": {
    "shoe_isolated": false,
    "crop": [0, 0, 1080, 1920],
    "reason": "full",
    "image_size": [1080, 1920],
    "crop_jpeg_base64": null
  },
  "verifier": null,
  "relevance": "irrelevant",
  "scores": {"footwear": 0.08, "irrelevant": 0.12, "order": 0.31, "delivery_notice": 0.11, "garbage": 0.12},
  "embedding_model": "google/siglip-base-patch16-224",
  "image_kind": "order",
  "order": {"order_number": "87610", "model": "53698_003", "size": "38.5"},
  "delivery": null
}
```

Delivery notice (WATI **1057**, `tests/fixtures/wati_1057.jpg`):

```json
{
  "status": "delivery_notice",
  "image_kind": "delivery_notice",
  "order": null,
  "delivery": {"tracking_number": "102312132", "status": "on_the_way"}
}
```

A tracking/order number on a shipment email must not by itself make the image an ORDER. Classify by primary purpose.

Permanent fixtures: WATI **736** clothing ad → `garbage`; WATI **753** (`tests/fixtures/order_87610.jpg`, order `#87610` / Kristen 38.5 / `53698_003`) → `order`; WATI **1162** (`tests/fixtures/wati_1162.jpg`, `אישור הזמנה CS2247177794`, Judy `50724_001`) → `order` even though the product is visually identifiable; WATI **1057** On The Way tracking → `delivery_notice`.

## Decide (`POST /match/image/decide`)

CRM fills `verifier.images` (customer crop + packshots), calls OpenAI, then posts the raw output:

```json
{
  "candidates": [{"model": "51604_A", "score": 0.78, "best_image_type": "pers", "model_id": 1}],
  "openai_output": {"candidates": []}
}
```

```json
{
  "status": "match",
  "match": {"model": "51604_A", "score": 0.78, "best_image_type": "pers", "model_id": 1},
  "confidence": 0.94,
  "reason": "unique_same_model",
  "verification": [],
  "candidates": []
}
```

Or `"status": "uncertain"` with `"match": null`. Confidence is diagnostic, not a calibrated probability.

Acceptance: exactly one verifier `same` without an exclusionary shape/pattern contradiction. Two sames, zero sames, or a failed OpenAI payload → `uncertain`.

## HTTP Status

```text
200 - ranked or decided
400 - invalid request/payload or INVALID_IMAGE
401 - missing or invalid API key
503 - catalog is not loaded
500 - encoder/service-level failure
```

## Responsibility Boundary

Python: isolate → scene (shoe / order / delivery / garbage / unknown) → SigLIP Top-N for shoes and for unknown fallback → verifier prompt/schema → MATCH/UNCERTAIN policy. Garbage requires positive irrelevance vs footwear, not a leftover after a failed crop. Order extract is regex on OCR text (no OpenAI).

Node: WATI download → S3 → `/match/image` → OpenAI Responses (`watiImageIdentity`) for shoes and unknown fallback → `/match/image/decide` → persist `matched` / `uncertain` / `order` / `garbage` / `unknown`. Do not coerce `unknown` to `shoe` or `garbage`.

Do not use SigLIP cosine as a business identity cutoff. Two-tower `like_score` is unchanged.
