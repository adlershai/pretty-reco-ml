# pretty-reco-ml

Python/ML service for the Pretty Ballerinas recommendation system.

Python: 3.12.10

This repository is independent from `pretty-crm-api`. It does **not** access MySQL. Communication with `pretty-crm-api` will go through a defined API/job contract.

## Service boundary

```text
pretty-crm-api
        |
        | model/image payload
        v
pretty-reco-ml
        |
        | embedding result
        v
pretty-crm-api
        |
        v
MySQL
```

`pretty-crm-api` owns:

- database access
- model CSV import
- model IDs
- writing embeddings to MySQL
- orchestration

`pretty-reco-ml` owns:

- image loading
- image preprocessing
- vision encoding
- embedding generation
- training-data loading through the DB API (no direct MySQL)
- customer recommendation
- packshot watermark stamp and decode

## Folder layout

```text
app.py                 HTTP service
embeddings/            image identification, catalog, frozen D
watermark_v2/          V2 packshot watermark
recommend/             customer ranking and the two-tower model
data/                  DB API client and training-data loading
artifacts/             shipped weights, including frozen D
tests/                 service tests
local/                 gitignored research, caches, snapshots, and outputs
```

## Local setup

Use the same **major.minor.patch** Python version locally and in production: **3.12.10**.

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
```

Linux:

```bash
source .venv/bin/activate
```

Confirm the interpreter is the venv copy:

```bash
python --version
where python
```

Linux:

```bash
which python
```

Install dependencies:

```bash
pip install -r requirements.txt
```

The first run downloads SigLIP weights into the local Hugging Face cache (outside Git).

Smoke test:

```bash
python -m embeddings.worker --version
```

## HTTP service

Local / production process (loopback only):

```bash
uvicorn app:app --host 127.0.0.1 --port 8000 --env-file .env
```

Do not publish port 8000. On **adler**, Nginx should proxy `https://ai.adler-backend.com` to `http://127.0.0.1:8000`.

| Endpoint | Auth | Purpose |
| --- | --- | --- |
| `GET /health` | none | service status, model version, vector dimension |
| `GET /recommend/customers/{model}` | none | ranked customer IDs (`?limit=1–200`, default 100). Last purchase under 60 days is excluded, then sort by `like_score` (0–1 taste affinity). |
| `POST /embeddings/models` | header `X-API-Key` | same JSON contract as the CLI worker |
| `POST /embeddings/query` | header `X-API-Key` | one image (base64) → embedding + footwear/irrelevant gate |
| `POST /match/image` | header `X-API-Key` | isolate + SigLIP Top-N; returns `needs_verification` + verifier payload (no OpenAI) |
| `POST /match/image/decide` | header `X-API-Key` | OpenAI verifier JSON → `match` or `uncertain` |
| `POST /embeddings/text` | header `X-API-Key` | multilingual text → normalized embedding(s) |
| `POST /similarity/text` | header `X-API-Key` | query text + candidate vectors → cosine Top-K |
| `POST /analyst-memory/upsert` | header `X-API-Key` | batch upsert of one RRAI analyst namespace; absent ids are kept |
| `POST /analyst-memory/search` | header `X-API-Key` | query text + namespace → cosine Top-K from the stored index |
| `GET /analyst-memory/status` | header `X-API-Key` | per-namespace counts, model, and open reconcile sessions |
| `POST /analyst-memory/reconcile/begin` | header `X-API-Key` | start a staged rebuild for one namespace |
| `POST /analyst-memory/reconcile/items` | header `X-API-Key` | stage authoritative items; not searchable yet |
| `POST /analyst-memory/reconcile/commit` | header `X-API-Key` | swap the staged set in one transaction |
| `POST /analyst-memory/reconcile/abort` | header `X-API-Key` | drop a staged rebuild |
| `POST /memory/recognize` | header `X-API-Key` | Pretty recognition memory from the CRM snapshot (`current.json`) |
| `POST /memory/similar` | header `X-API-Key` | Pretty case/handling memory from the CRM snapshot |
| `POST /memory/reload` | header `X-API-Key` | 04:00 load of `current.json`; swaps the live index only after a full rebuild |
| `POST /catalog/refresh` | header `X-API-Key` | rebuild the visual catalog from persisted embeddings and atomically swap the live index |
| `GET /catalog/refresh` | header `X-API-Key` | last catalog refresh job id/status, image count, and model count |

Set `RECO_API_KEY` in the environment (see `.env.example`). Never commit the key. Pretty memory reads `PRETTY_MEMORY_SNAPSHOT_DIR/current.json` (default `/home/ubuntu/pretty-memory`). Missing snapshot on a cold start → 503 `snapshot_not_loaded`. A failed 04:00 reload keeps the previous live index. CRM `review_status` values are `unreviewed`, `draft`, and `approved`; approved ranks above unreviewed. Retrieval eval is separate from pytest. It uses the same production `TextEncoder` (`intfloat/multilingual-e5-small`) and `PrettyMemoryIndex` path as `/memory/recognize` and `/memory/similar`:

```bash
python local/research/pretty_memory_eval.py
```

It reports `hit@1`, `hit@3`, `recall@5`, and queries per mode (`recognition` vs `case`) from `local/research/pretty_memory_fixture.json`. First run downloads the embedding weights. The result is a baseline of real retrieval, not a guaranteed-pass test.

Catalog visual matching uses per-view 768-d SigLIP vectors (`main` / `pers` / `side` / `det` stay separate; model score is the best view). A model without a detail photo is valid. On-feet and inspiration photos stay out of the index. The verifier still compares main, perspective, and side only. Tall screenshots are cropped to pale product panels before encoding. Audit/refresh stale CDN hashes:

```bash
python -m embeddings.catalog_integrity --audit --models 52160_001,52792_006
python -m embeddings.catalog_integrity --refresh-stale --models 52160_001
python local/research/refresh_training_manifest.py
python local/research/match_benchmark.py
python local/research/verifier_eval.py
python local/research/pretty_memory_eval.py
```

`python local/research/refresh_training_manifest.py` is the first step of a recognition training cycle. It rebuilds the model-level manifest from the current catalog, existing SigLIP rows, and the pinned 264 holdout ids. New eligible models join the training pool. The command writes a versioned manifest and a coverage report under `local/outputs/recognition_eval/manifests/`, and it does not encode images or rebuild the recognition index.

The evaluation dataset and frozen SigLIP baseline use that manifest. Validation ids are persisted in `data/metric_validation_ids.json` and are taken only from the training pool. Shop screenshots are exact SKU matches on prettyballerinas.co.il. Held-out packshots are structural diagnostics and are not counted as identity hits.

```bash
python local/research/build_recognition_dataset.py
python local/research/product_screenshots.py
python local/research/siglip_baseline.py
```

`product_screenshots` needs Playwright and Chromium in the evaluation environment (`pip install playwright` and `playwright install chromium`). That package is not part of the production service install.

The Winter 2026 packshot diagnostic searches only the stored embeddings of the models in that folder. It does not change the production index:

```bash
python local/research/w26_packshot_diagnostic.py --images local/outputs/w26_packshots/files
```

```bash
curl http://127.0.0.1:8000/health
curl -s -X POST http://127.0.0.1:8000/embeddings/models ^
  -H "Content-Type: application/json" ^
  -H "X-API-Key: %RECO_API_KEY%" ^
  --data @examples/40724_001.json
```

Nginx/DNS/SSL for `ai.adler-backend.com` is a separate ops step.

## Image embeddings

Packshot URLs in the JSON payload are encoded independently per view (`main`, `pers`, `side`, `det`). Views are not averaged. The worker does not invent URLs; callers pass explicit addresses. App product images use:

```text
https://media.adler.co.il/app/products/{model}.jpg
https://media.adler.co.il/app/products/{model}_pers.jpg
https://media.adler.co.il/app/products/{model}_side.jpg
https://media.adler.co.il/app/products/{model}_det.jpg
```

Detail is optional. A missing `_det.jpg` is `IMAGE_NOT_FOUND` for that view and the other views still succeed. Backfill only the missing detail rows with:

```bash
python -m embeddings.backfill_detail
```

If the catalog reload fails after the rows are stored, the command exits non-zero. Retry only the reload with `python -m embeddings.backfill_detail --refresh-only`.

| Field | Value |
| --- | --- |
| Model name | `google/siglip-base-patch16-224` (SigLIP) |
| Source / library | Hugging Face `transformers` (`AutoModel.get_image_features`, `SiglipImageProcessorPil`) |
| Embedding dimension | 768 |
| License | Apache 2.0 |
| Device | CUDA if available, otherwise CPU |
| Python packages | `torch`, `transformers`, `Pillow`, `requests`, `numpy` |

**Why SigLIP:** it is the preferred candidate in the task brief, has a stable open-source checkpoint, is commercially usable, runs on CPU for development, and produces a 768-d vector sized for product similarity without pulling in a giant So400m checkpoint.

**Normalization:** SigLIP `get_image_features` does not return unit-length vectors. `VisionEncoder` L2-normalizes every embedding so cosine similarity equals a dot product. All images use the same preprocessing and normalization.

Batch size defaults to 12 and is configurable with `--batch-size` or `EMBEDDING_BATCH_SIZE`.

### Manual validation

From the repo root, with `.venv` active:

```bash
python -m embeddings.worker examples/40724_001.json
```

Expected: three embeddings for `40724_001` (`main`, `pers`, `side`), exit code 0, and a single JSON object on stdout. Logs such as `vision device: cpu` go to stderr.

If a view is missing on the CDN (CloudFront often returns HTTP 403 for absent objects), that view is recorded as `IMAGE_NOT_FOUND` and other views still succeed.

## Packshot watermark

New 1024 packshots are stamped with the V2 model id before WebP conversion. Existing V1 collections are not restamped. The stamp reads model ids from `get_reco_model_codes`, not from the embedding catalog. Filename codes match the DB model code exactly, except the listed legacy spellings such as `35663_I` → `35663.I` and `40724_R` → `40724.R`. An unresolved filename is skipped and reported.

```bash
python -m watermark_v2.stamp_packshots --dir PATH
```

`POST /match/image` checks V2 first. A V2 image never falls through to V1. If V2 is absent, the V1 reader runs. A failed watermark read falls back to image recognition.

Tests (downloads `40724_001` at runtime; the image is not committed):

```bash
python -m pytest
```

## Production

Deploy with an isolated environment. Do **not** replace the server's system Python, change Python used by other applications, modify global packages, or reuse existing system-level virtualenvs.

Example layout on **adler** (`3.71.237.152`):

```text
/home/ubuntu/pretty-reco-ml/
    .venv/
```

This sits next to `pretty-crm-api`, `pretty-db-connect`, and `rrai-backend`. Do not deploy this repo to **lunara** (`3.22.1.120`).

System Python on adler remains 3.8.10. This app uses an isolated 3.12.10 interpreter (via uv) and `.venv`. On CPU hosts, install `torch` from the PyTorch CPU index so pip does not pull CUDA wheels.

## Training dataset

Training data is loaded from `https://db.adler-backend.com` (`DB_NAME=payments`). Python does **not** connect to MySQL.

```bash
python -m data.load_training_data
python -m data.dataset_builder --latest
python -m data.dataset_builder --snapshot local/snapshots/<timestamp>
```

Raw snapshots go to `local/snapshots/<timestamp>/` (`purchases.parquet`, `customers.parquet`, `models.parquet`, `metadata.json`). Sequential two-tower examples go to `local/snapshots/<timestamp>/dataset/`. Generated local data is gitignored under `local/`.

ML purchase history starts on **2019-01-01**. Pre-2019 rows are dropped before sequential examples and live customer encoding. Rebuild a side-by-side dataset without overwriting V1:

```bash
python -m data.dataset_builder --snapshot local/snapshots/<timestamp> --output-dirname dataset_2019 --train-end 2026-04-27T21:00:00+00:00 --validation-end 2026-06-26T21:00:00+00:00
python -m recommend.train --snapshot local/snapshots/<timestamp>/dataset_2019 --embedding-dim 64 --artifact-dir artifacts/the_pretty_model_2019_v1
```

Each training row is a positive pair: customer history **before** time T plus the model purchased at T. The first purchase per customer is kept in the raw snapshot for later cold-start use, but it is not a sequential training example. Missing target models and models without a usable visual vector are counted and excluded.

Temporal split is by target purchase date. Set `TRAIN_END` and `VALIDATION_END` (or `--train-end` / `--validation-end`). If unset, the default is latest purchase date minus 120 / 60 days. If the snapshot is shorter than 120 days, unique-date quantiles (70% / 85%) are used instead.

This step does not train a model.

## Two-tower training

Train the compact two-tower recommender from a prepared dataset (no MySQL):

```bash
python -m recommend.train --latest
python -m recommend.train --snapshot local/snapshots/<timestamp> --compare 64,128
python -m recommend.train --snapshot local/snapshots/<timestamp>/dataset --embedding-dim 128
```

Default comparison is 64D vs 128D. 256D is optional (`--include-256`). The selected artifact is written to `artifacts/the_pretty_model_v1/`. Training dumps stay gitignored; the promoted v1 weights are committed so Adler can serve ranking once the CRM API exists.

CPU thread count defaults to `TORCH_NUM_THREADS=2`. CUDA is used when available. Early stopping watches validation Recall@10.

After a customer purchase, re-run the Customer Tower only. After a new shoe is added, run the Model Tower only. Retrain both towers at end of season (or ~3–4k new purchases) and promote only if validation/test metrics improve.

## New-model customer ranking

Score current customers against cold-start new shoes with the frozen `the_pretty_model_v1` artifact. This does **not** retrain.

```bash
python -m recommend.run --new-models path/to/load.csv --latest
python -m recommend.run --new-models path/to/load.csv --snapshot local/snapshots/<timestamp>
```

`--new-models` is a headerless CSV; column A is the model code. New catalog rows (visual + categoricals) are loaded through the DB API (`type=proc` `get_reco_model_representation`). Customer history comes from the latest snapshot. New model codes are not inserted into history.

Writes gitignored files under `local/outputs/`:

| File | Contents |
| --- | --- |
| `new_models_customer_ranking.csv` | Top 100 customers per new model (`similarity_score`, not a probability) |
| `customer_new_model_matches.csv` | Top 6 new models per customer |
| `new_models_top_customers.md` | Human Top 10 plus overlap / score summary |

Historical shoe→customer Recall@K is **not** computed here: it would re-encode every candidate customer as-of each purchase T. Live ranking is the phase-3 deliverable.

## Current scope

The ranking HTTP contract is `GET /recommend/customers/{model}`. The model returns `like_score` (0–1 taste affinity from an isotonic map of raw cosine). Recency does not change `like_score`. Customers who purchased in the last 60 days are dropped as a serving rule, then the rest are sorted by `like_score`. Default `limit` is 100 (max 200). Year filters live in CRM.

```bash
python -m recommend.fit_like_calibrator --latest
python -m recommend.report_like_score --new-models path/to/load.csv --latest
```

This writes `local/outputs/like_score_report.md`. Snapshots, ranking dumps, and caches stay under gitignored `local/`. Weaviate, store UI, and automatic outreach remain out of scope.


## Generic text similarity

`pretty-reco-ml` is also the shared vector service for non-image similarity workloads. The first consumer is Pretty WATI support memory.

- Model: `intfloat/multilingual-e5-small` by default (override with `TEXT_EMBEDDING_MODEL`).
- The service owns text encoding and cosine ranking.
- The caller owns persistence, namespaces/datasets, authorization semantics, business logic, ticket ownership, authority and action selection.
- This service does not read or write MySQL for support memory.
- For Pretty 2.0, this repository is a representation/similarity service only. It never decides what customer-service action Pretty should take.

`POST /embeddings/text` accepts up to 64 texts and returns normalized **passage** vectors.

`POST /similarity/text` encodes `query_text` with the E5 **query** prefix, then ranks caller-supplied candidate vectors (up to 5,000) by cosine Top-K. Store those candidates with `/embeddings/text` so query and passage stay in the matching E5 spaces.

## Analyst memory index

RRAI remains authoritative for analyst memory. This service stores the derived documents and passage vectors for retrieval. It does not decide whether an observation matches a memory, and it does not use the Pretty case snapshot (`/memory/recognize`, `/memory/similar`).

Identity is `(app_key, worker_key, memory_id)`. `app_key` is `rrai`. `worker_key` is one of `reddit-analyst`, `trends-analyst`, `financial-news-analyst`, `x-analyst`, `app-store-analyst`. Namespaces are filtered before Top-K. There is no 200-item or 5,000-item cap on the stored namespace. `top_k` limits only the response (1–100).

Stored text is a compact document (subject, assessment, entities, and other descriptive lines). Dates and open/closed status are metadata. The E5 encoder truncates every input at 512 tokens. Memory documents use the passage prefix. Observation search uses the query prefix. `score` is cosine similarity, not a probability.

Upsert rules:

- A new `memory_id` is inserted. Changed text at a higher `version` replaces the vector. The same text at a newer `version` updates status and dates and does not re-encode.
- Repeating the same version, text, status, and dates is an unchanged no-op.
- An older version is `rejected_stale` and does not overwrite. The same version with different text, status, or dates is `rejected_conflict`.
- Items missing from a batch are left in place.

The index file is `ANALYST_MEMORY_INDEX_DIR/index.sqlite` (default `/home/ubuntu/analyst-memory`). A process restart loads that file. One process shares a single index instance and its lock. Reconcile stages rows first; search keeps the previous namespace until `commit`, which replaces the namespace in one transaction. `expected_count` must match the staged rows, so a partial upload cannot commit. A staged version older than the live version, or the same version with different text, status, or dates, rejects the commit and leaves the searchable namespace unchanged. A live memory that was added or changed after the session began, and is missing from the staged set, also rejects the commit. Rows that still match the snapshot taken at `begin` can be removed. Abort discards the stage. A normal upsert is not a rebuild.

```bash
python local/research/analyst_memory_eval.py
```

That report lists neighbor memories for a small reviewed set (paraphrase, opposing evidence, same company on another development). It is a retrieval readout, not a match decision.

For stable Pretty 2.0 telemetry, every candidate must have a non-empty unique `id`. Results contain explicit `rank` (1-based), `id`, and cosine `score`. Equal scores are ordered by candidate id so ranking is deterministic. `GET /health` exposes `text_embedding_model` without forcing the text encoder to load.
