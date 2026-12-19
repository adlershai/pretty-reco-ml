"""Write the footwear metric-learning manifest from the live recognition catalog.

Usage:
    python -m data.prepare_metric_catalog
    python -m data.prepare_metric_catalog --new-split

Reads models.sub_category and existing SigLIP keys through the DB API.
Does not encode images and does not write MySQL.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from data.config import LOCAL_ROOT, load_dotenv
from data.db_client import DbApiClient, DbApiHttpError, DbApiResponseError
from embeddings.metric_catalog import (
    DEFAULT_HOLDOUT_FRACTION,
    EMBEDDING_MODEL,
    MIN_TRAIN_MODELS,
    build_manifest,
    summarize,
)
from embeddings.vision_encoder import SIGLIP_MODEL_ID

KEY_CHUNK = 400
OUT_DIR = LOCAL_ROOT / "outputs" / "metric_catalog"
HOLDOUT_PATH = Path(__file__).resolve().parent / "metric_holdout_ids.json"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare the footwear metric-learning catalog manifest")
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    parser.add_argument("--holdout-file", type=Path, default=HOLDOUT_PATH)
    parser.add_argument("--holdout-fraction", type=float, default=DEFAULT_HOLDOUT_FRACTION)
    parser.add_argument(
        "--new-split",
        action="store_true",
        help="Choose a new held-out set and overwrite the persisted model ids",
    )
    return parser.parse_args(argv)


def load_held_out_ids(path: Path) -> set[int]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return {int(model_id) for model_id in payload["model_ids"]}


def save_held_out_ids(path: Path, model_ids: set[int], *, fraction: float) -> None:
    payload = {
        "fraction": fraction,
        "minimum_train": MIN_TRAIN_MODELS,
        "model_ids": sorted(model_ids),
    }
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def load_catalog_models(client: DbApiClient) -> tuple[list[dict], str]:
    """Read models, including toe_shape once that column exists."""
    try:
        rows = client.select(
            "models",
            fields=["id", "model", "main_category", "sub_category", "toe_shape"],
            order_by="id ASC",
        )
        return rows, "present"
    except (DbApiHttpError, DbApiResponseError) as exc:
        if "toe_shape" not in str(exc).lower():
            raise
        rows = client.select(
            "models",
            fields=["id", "model", "main_category", "sub_category"],
            order_by="id ASC",
        )
        return rows, "column_absent"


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
    models, toe_shape_status = load_catalog_models(client)
    model_ids = [int(row["id"]) for row in models]
    keys = load_embedding_keys(client, model_ids)
    fraction = float(args.holdout_fraction)
    pinned = None if args.new_split or not args.holdout_file.exists() else load_held_out_ids(args.holdout_file)
    manifest = build_manifest(
        models,
        keys,
        holdout_fraction=fraction,
        held_out_ids=pinned,
        embedding_model=EMBEDDING_MODEL,
        toe_shape_status=toe_shape_status,
    )
    if pinned is None:
        save_held_out_ids(
            args.holdout_file,
            {int(row["model_id"]) for row in manifest if row["split"] == "held_out"},
            fraction=fraction,
        )
    report = summarize(manifest, holdout_fraction=fraction)
    report["embedding_model"] = SIGLIP_MODEL_ID
    report["holdout_source"] = "new_split" if pinned is None else args.holdout_file.name
    write_outputs(args.out, manifest, report)
    return report


def main(argv: list[str] | None = None) -> int:
    report = run(argv)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
