"""Regenerate the recognition manifest, then reconcile it. Do not encode or reindex.

Usage:
    python -m evaluation.refresh_training_manifest

Reads the current models table, existing SigLIP keys, and the pinned holdout.
Writes a versioned manifest and a coverage report. Leaves embedding rows and
the recognition index untouched.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from data.config import LOCAL_ROOT, load_dotenv
from data.db_client import DbApiClient
from data.prepare_metric_catalog import (
    HOLDOUT_PATH,
    load_catalog_models,
    load_embedding_keys,
    load_held_out_ids,
    write_outputs,
)

VALIDATION_PATH = HOLDOUT_PATH.with_name("metric_validation_ids.json")
from embeddings.catalog_index import CACHE_DIR, CACHE_META
from embeddings.metric_catalog import EMBEDDING_MODEL, build_manifest, summarize
from evaluation.manifest_refresh import (
    coverage,
    diff_manifests,
    manifest_fingerprint,
    reconcile_sources,
)

PREVIOUS_DIR = LOCAL_ROOT / "outputs" / "metric_catalog"
OUT_ROOT = LOCAL_ROOT / "outputs" / "recognition_eval" / "manifests"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Refresh and reconcile the recognition training manifest")
    parser.add_argument("--previous", type=Path, default=PREVIOUS_DIR / "manifest.jsonl")
    parser.add_argument("--holdout-file", type=Path, default=HOLDOUT_PATH)
    parser.add_argument("--validation-file", type=Path, default=VALIDATION_PATH)
    parser.add_argument("--out", type=Path, default=OUT_ROOT)
    parser.add_argument("--index-meta", type=Path, default=CACHE_DIR / CACHE_META)
    return parser.parse_args(argv)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def load_index_payload(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    return payload if isinstance(payload, dict) else None


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def build_report(
    *,
    previous: list[dict[str, Any]],
    manifest: list[dict[str, Any]],
    embedding_keys: list[tuple[int, str]],
    index_payload: dict[str, Any] | None,
    pinned: set[int],
    validation_ids: set[int],
    holdout_file: Path,
    generated_at: str,
) -> dict[str, Any]:
    fingerprint = manifest_fingerprint(manifest)
    summary = summarize(manifest, holdout_fraction=0.10)
    summary["embedding_model"] = EMBEDDING_MODEL
    summary["holdout_source"] = holdout_file.name
    changes = diff_manifests(previous, manifest)
    sources = reconcile_sources(
        manifest=manifest,
        embedding_keys=embedding_keys,
        index_payload=index_payload,
        pinned_holdout=pinned,
        pinned_validation=validation_ids,
    )
    return {
        "generated_at": generated_at,
        "manifest_version": fingerprint,
        "previous_manifest_rows": len(previous),
        "coverage": coverage(manifest),
        "changes": changes,
        "reconciliation": sources,
        "catalog_summary": summary,
    }


def run(argv: list[str] | None = None) -> dict[str, Any]:
    args = parse_args(argv)
    load_dotenv()
    previous = load_jsonl(args.previous)
    pinned = load_held_out_ids(args.holdout_file) if args.holdout_file.is_file() else set()
    validation_ids = load_held_out_ids(args.validation_file) if args.validation_file.is_file() else set()
    client = DbApiClient()
    models, toe_shape_status = load_catalog_models(client)
    model_ids = [int(row["id"]) for row in models]
    embedding_keys = load_embedding_keys(client, model_ids)
    manifest = build_manifest(
        models,
        embedding_keys,
        held_out_ids=pinned,
        embedding_model=EMBEDDING_MODEL,
        toe_shape_status=toe_shape_status,
    )
    generated_at = datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")
    report = build_report(
        previous=previous,
        manifest=manifest,
        embedding_keys=embedding_keys,
        index_payload=load_index_payload(args.index_meta),
        pinned=pinned,
        validation_ids=validation_ids,
        holdout_file=args.holdout_file,
        generated_at=generated_at,
    )
    version = str(report["manifest_version"])
    version_dir = args.out / f"{generated_at.replace(':', '').replace('-', '')}-{version}"
    write_jsonl(version_dir / "manifest.jsonl", manifest)
    write_json(version_dir / "coverage.json", report)
    write_outputs(PREVIOUS_DIR, manifest, report["catalog_summary"])
    report["manifest_path"] = str(version_dir / "manifest.jsonl")
    write_json(version_dir / "coverage.json", report)
    return report


def main(argv: list[str] | None = None) -> int:
    report = run(argv)
    changes = report["changes"]
    reconciliation = report["reconciliation"]
    holdout = reconciliation["holdout"]
    print(
        json.dumps(
            {
                "manifest_version": report["manifest_version"],
                "manifest_path": report["manifest_path"],
                "models": report["coverage"]["models"],
                "splits": report["coverage"]["splits"],
                "new_models": len(changes["new_models"]),
                "removed_models": len(changes["removed_models"]),
                "view_changes": len(changes["view_changes"]),
                "category_changes": len(changes["category_changes"]),
                "split_changes": len(changes["split_changes"]),
                "missing_labels": len(reconciliation["missing_labels"]),
                "missing_toe_shape": len(reconciliation["missing_toe_shape"]),
                "exclusions": len(reconciliation["exclusions"]),
                "index_state": reconciliation["index_state"],
                "holdout_preserved": holdout["preserved"],
                "holdout_pinned": holdout["pinned"],
                "validation_preserved": reconciliation["validation"]["preserved"],
                "validation_pinned": reconciliation["validation"]["pinned"],
                "actions": reconciliation["actions"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
