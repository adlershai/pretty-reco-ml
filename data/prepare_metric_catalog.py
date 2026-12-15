"""Write the footwear metric-learning manifest from the live recognition catalog.

Usage:
    python -m data.prepare_metric_catalog
    python -m data.prepare_metric_catalog --out local/outputs/metric_catalog

Reads models.sub_category and existing SigLIP keys through the DB API.
Does not encode images and does not write MySQL.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from data.config import LOCAL_ROOT, load_dotenv
from data.db_client import DbApiClient
from embeddings.metric_catalog import (
    DEFAULT_HOLDOUT_FRACTION,
    EMBEDDING_MODEL,
    build_manifest,
    summarize,
)
from embeddings.vision_encoder import SIGLIP_MODEL_ID

KEY_CHUNK = 400
OUT_DIR = LOCAL_ROOT / "outputs" / "metric_catalog"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare the footwear metric-learning catalog manifest")
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    parser.add_argument("--holdout-fraction", type=float, default=DEFAULT_HOLDOUT_FRACTION)
    return parser.parse_args(argv)


def load_embedding_keys(client: DbApiClient, model_ids: list[int]) -> list[tuple[int, str]]:
    keys: list[tuple[int, str]] = []
    for start in range(0, len(model_ids), KEY_CHUNK):
        batch = model_ids[start : start + KEY_CHUNK]
        rows = client.proc(
            "get_reco_embedding_keys",
            {"modelIds": batch, "embeddingModel": SIGLIP_MODEL_ID},
        )
        for row in rows:
            keys.append((int(row["model_id"]), str(row["image_type"])))
    return keys


def write_outputs(out_dir: Path, manifest: list[dict], report: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.jsonl"
    with manifest_path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in manifest:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    (out_dir / "report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def run(argv: list[str] | None = None) -> dict:
    args = parse_args(argv)
    load_dotenv()
    client = DbApiClient()
    models = client.select("models", fields=["id", "model", "sub_category"], order_by="id ASC")
    model_ids = [int(row["id"]) for row in models]
    keys = load_embedding_keys(client, model_ids)
    manifest = build_manifest(
        models,
        keys,
        holdout_fraction=float(args.holdout_fraction),
        embedding_model=EMBEDDING_MODEL,
        toe_shape_status="column_absent",
    )
    report = summarize(manifest, holdout_fraction=float(args.holdout_fraction))
    report["embedding_model"] = SIGLIP_MODEL_ID
    write_outputs(args.out, manifest, report)
    return report


def main(argv: list[str] | None = None) -> int:
    report = run(argv)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
