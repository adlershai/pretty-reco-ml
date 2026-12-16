"""Classify catalog toe shape and store it on models.

Usage:
    python -m data.backfill_toe_shape --dry-run --limit 5
    python -m data.backfill_toe_shape --model 46407.B
    python -m data.backfill_toe_shape --reclassify

Skips a model whose stored image fingerprint is unchanged. Manual labels are
kept unless --override-manual is set. Does not encode SigLIP embeddings.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import requests

from data.config import LOCAL_ROOT, load_dotenv
from data.db_client import DbApiClient, DbApiError
from embeddings.metric_catalog import map_training_category
from embeddings.toe_shape import (
    classification_action,
    classify_views,
    image_fingerprint,
    packshot_urls,
    reachable_urls,
    representative_models,
    toe_shape_settings,
)
from embeddings.vision_encoder import SIGLIP_MODEL_ID

OUT_DIR = LOCAL_ROOT / "outputs" / "toe_shape"
MODEL_FIELDS = [
    "id",
    "model",
    "sub_category",
    "toe_shape",
    "toe_shape_source",
    "toe_shape_image_hash",
]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Backfill model toe_shape from catalog images")
    parser.add_argument("--model", default="", help="One model code")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument(
        "--representative",
        action="store_true",
        help="Spread the limit across footwear categories instead of taking the first ids",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--reclassify", action="store_true", help="Ask again when the images are unchanged")
    parser.add_argument(
        "--override-manual",
        action="store_true",
        help="Replace a manually corrected label",
    )
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    return parser.parse_args(argv)


def load_models(client: DbApiClient) -> list[dict[str, Any]]:
    try:
        return client.select("models", fields=MODEL_FIELDS, order_by="id ASC")
    except DbApiError as exc:
        message = str(exc).lower()
        if "toe_shape" in message or "unknown column" in message:
            raise SystemExit(
                "models.toe_shape is missing. Apply pretty-crm-api/ops/sql/models-toe-shape.sql on payments first."
            ) from exc
        raise


def load_view_hashes(client: DbApiClient, model_ids: list[int]) -> dict[int, list[tuple[str, str]]]:
    grouped: dict[int, list[tuple[str, str]]] = defaultdict(list)
    rows = client.select(
        "reco_model_image_embeddings",
        fields=["model_id", "image_type", "image_hash", "embedding_model"],
    )
    wanted = set(model_ids)
    for row in rows:
        if str(row.get("embedding_model") or "") != SIGLIP_MODEL_ID:
            continue
        model_id = int(row["model_id"])
        if model_id not in wanted:
            continue
        grouped[model_id].append((str(row["image_type"]), str(row.get("image_hash") or "")))
    return grouped


def openai_complete(request: dict[str, Any]) -> Any:
    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not set")
    response = requests.post(
        "https://api.openai.com/v1/responses",
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        json=request,
        timeout=120,
    )
    if not response.ok:
        detail = response.text[:300].replace("\n", " ")
        raise RuntimeError(f"{response.status_code} {detail}")
    return response.json()


def run(argv: list[str] | None = None) -> dict[str, Any]:
    args = parse_args(argv)
    load_dotenv()
    client = DbApiClient()
    models = load_models(client)
    if args.model:
        code = args.model.strip()
        models = [row for row in models if str(row.get("model") or "") == code]
    hashes = load_view_hashes(client, [int(row["id"]) for row in models]) if models else {}
    if args.representative:
        candidates = []
        for row in models:
            model_id = int(row["id"])
            if not hashes.get(model_id):
                continue
            candidates.append(
                {
                    **row,
                    "model_id": model_id,
                    "category": map_training_category(row.get("model"), row.get("sub_category")),
                }
            )
        models = representative_models(candidates, limit=args.limit or 100)
    elif args.limit and args.limit > 0:
        models = models[: args.limit]
    settings = toe_shape_settings()
    counts: Counter[str] = Counter()
    labels: Counter[str] = Counter()
    failures: list[dict[str, Any]] = []
    input_tokens = 0
    output_tokens = 0
    reasoning_tokens = 0
    reasoning_seen = False
    cached_input_tokens = 0
    estimated_cost_usd = 0.0
    models_used: set[str] = set()
    for row in models:
        model_id = int(row["id"])
        code = str(row.get("model") or "")
        view_hashes = hashes.get(model_id) or []
        views = [view for view, _digest in view_hashes]
        urls = reachable_urls(packshot_urls(code, views))
        views = [view for view in views if view in urls]
        if not views:
            counts["missing_images"] += 1
            continue
        fingerprint = image_fingerprint(view_hashes)
        action = classification_action(
            stored_source=row.get("toe_shape_source"),
            stored_hash=row.get("toe_shape_image_hash"),
            fingerprint=fingerprint,
            reclassify=bool(args.reclassify),
            override_manual=bool(args.override_manual),
        )
        if action != "classify":
            counts[action] += 1
            continue
        if args.dry_run:
            counts["dry_run"] += 1
            continue
        print(f"classify {code}", file=sys.stderr, flush=True)
        try:
            result = classify_views(
                code,
                urls,
                openai_complete,
                settings=settings,
            )
            label = result.label
            client.update(
                "models",
                model_id,
                ["toe_shape", "toe_shape_source", "toe_shape_image_hash"],
                [label, "auto", fingerprint],
            )
        except Exception as exc:  # noqa: BLE001 - one model must not stop the backfill
            counts["failed"] += 1
            failures.append({"model_id": model_id, "model": code, "error": str(exc)})
            print(f"fail {code}: {exc}", file=sys.stderr, flush=True)
            continue
        input_tokens += result.input_tokens
        output_tokens += result.output_tokens
        cached_input_tokens += result.cached_input_tokens
        if result.reasoning_tokens is not None:
            reasoning_seen = True
            reasoning_tokens += result.reasoning_tokens
        if result.estimated_cost_usd is not None:
            estimated_cost_usd += result.estimated_cost_usd
        models_used.add(result.model)
        counts["classified" if label else "uncertain"] += 1
        labels[label or "null"] += 1
    report = {
        "embedding_model": SIGLIP_MODEL_ID,
        "classifier": settings.model,
        "reasoning_effort": settings.reasoning_effort,
        "image_detail": settings.image_detail,
        "models_returned": sorted(models_used),
        "models": len(models),
        "counts": dict(counts),
        "labels": dict(labels),
        "usage": {
            "input_tokens": input_tokens,
            "cached_input_tokens": cached_input_tokens,
            "output_tokens": output_tokens,
            "reasoning_tokens": reasoning_tokens if reasoning_seen else None,
            "estimated_cost_usd": round(estimated_cost_usd, 6),
        },
        "failures": failures,
        "dry_run": bool(args.dry_run),
        "images": "Catalog URLs are sent unchanged. Stored app packshots measure 1000x1024.",
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return report


def main(argv: list[str] | None = None) -> int:
    print(json.dumps(run(argv), indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
