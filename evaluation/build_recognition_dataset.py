"""Build the recognition evaluation manifest from the refreshed catalog.

Usage:
    python -m evaluation.refresh_training_manifest
    python -m evaluation.build_recognition_dataset
    python -m evaluation.build_recognition_dataset --skip-pages

Does not encode images, rewrite embeddings, or change the pinned holdout.
Shop pages are exact SKU matches on prettyballerinas.co.il.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import requests

from data.config import LOCAL_ROOT, REPO_ROOT
from data.prepare_metric_catalog import HOLDOUT_PATH, load_held_out_ids
from evaluation.manifest_refresh import holdout_status, manifest_fingerprint
from evaluation.recognition_dataset import (
    VALIDATION_FRACTION,
    apply_validation,
    catalog_queries,
    choose_validation_ids,
    dataset_fingerprint,
    historical_queries,
    index_models,
    leakage_errors,
    screenshot_queries,
)

STORE_URL = "https://www.prettyballerinas.co.il/wp-json/wc/store/v1/products"
VALIDATION_PATH = REPO_ROOT / "data" / "metric_validation_ids.json"
DEFAULT_MANIFEST = LOCAL_ROOT / "outputs" / "metric_catalog" / "manifest.jsonl"
DEFAULT_OUT = LOCAL_ROOT / "outputs" / "recognition_eval" / "dataset"
IMAGE_CANDIDATES = (
    Path(r"C:\Users\LENOVO\node-projects\pretty-ballerinas\pretty-crm-api\data\wati\image-eval\cache"),
    REPO_ROOT / "tests" / "fixtures",
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the recognition evaluation dataset")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--holdout-file", type=Path, default=HOLDOUT_PATH)
    parser.add_argument("--validation-file", type=Path, default=VALIDATION_PATH)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--image-root", type=Path, action="append", default=None)
    parser.add_argument("--skip-pages", action="store_true")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument(
        "--new-validation",
        action="store_true",
        help="Choose a new validation split and overwrite the persisted model ids",
    )
    return parser.parse_args(argv)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_validation_ids(path: Path) -> set[int]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return {int(model_id) for model_id in payload["model_ids"]}


def save_validation_ids(path: Path, model_ids: set[int]) -> None:
    payload = {
        "fraction": VALIDATION_FRACTION,
        "minimum_train": 2,
        "source": "train",
        "model_ids": sorted(model_ids),
    }
    write_json(path, payload)


def image_roots(extra: list[Path] | None) -> list[Path]:
    roots = list(extra or [])
    for path in IMAGE_CANDIDATES:
        if path.is_dir() and path not in roots:
            roots.append(path)
    return roots


def fetch_exact_sku(session: requests.Session, model: str) -> list[dict[str, str]]:
    response = session.get(STORE_URL, params={"search": model, "per_page": 20}, timeout=30)
    response.raise_for_status()
    payload = response.json()
    if not isinstance(payload, list):
        return []
    found = []
    for item in payload:
        if not isinstance(item, dict):
            continue
        if str(item.get("sku") or "").strip() != model:
            continue
        found.append({"sku": model, "permalink": str(item.get("permalink") or "")})
    return found


def resolve_pages(models: list[str], *, workers: int) -> dict[str, dict[str, Any]]:
    from evaluation.recognition_dataset import classify_shop_products

    pages: dict[str, dict[str, Any]] = {}

    def one(model: str) -> tuple[str, dict[str, Any]]:
        session = requests.Session()
        try:
            products = fetch_exact_sku(session, model)
        except (requests.RequestException, ValueError) as exc:
            return model, {
                "model": model,
                "status": "unavailable",
                "reason": "shop_error",
                "error": str(exc),
            }
        finally:
            session.close()
        return model, classify_shop_products(model, products)

    total = len(models)
    done = 0
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = [pool.submit(one, model) for model in models]
        for future in as_completed(futures):
            model, page = future.result()
            pages[model] = page
            done += 1
            if done == total or done % 250 == 0:
                print(f"pages {done}/{total}", flush=True)
    return pages


def run(argv: list[str] | None = None) -> dict[str, Any]:
    args = parse_args(argv)
    manifest = load_jsonl(args.manifest)
    pinned_holdout = load_held_out_ids(args.holdout_file) if args.holdout_file.is_file() else set()
    if args.new_validation or not args.validation_file.is_file():
        validation_ids = choose_validation_ids(manifest, fraction=VALIDATION_FRACTION, pinned=None)
        save_validation_ids(args.validation_file, validation_ids)
    else:
        validation_ids = choose_validation_ids(
            manifest,
            pinned=load_validation_ids(args.validation_file),
        )
    assigned = apply_validation(manifest, validation_ids)
    catalog, ambiguous = index_models(assigned)
    historical, dropped = historical_queries(
        catalog,
        ambiguous_models=ambiguous,
        image_roots=image_roots(args.image_root),
    )
    if args.skip_pages:
        pages: dict[str, dict[str, Any]] = {}
    else:
        codes = [
            str(row.get("model") or "")
            for row in assigned
            if row.get("split") in {"train", "validation", "held_out"} and row.get("model")
        ]
        pages = resolve_pages(codes, workers=args.workers)
    screenshots = screenshot_queries(assigned, pages)
    structural = catalog_queries(assigned)
    queries = historical + screenshots + structural
    unavailable = [page for page in pages.values() if page.get("status") == "unavailable"]
    ambiguous_pages = [page for page in pages.values() if page.get("status") == "ambiguous"]
    report = {
        "manifest_version": manifest_fingerprint(assigned),
        "dataset_version": dataset_fingerprint(queries),
        "holdout": holdout_status(pinned_holdout, assigned),
        "validation": {
            "file": str(args.validation_file),
            "count": len(validation_ids),
            "fraction": VALIDATION_FRACTION,
        },
        "leakage": leakage_errors(assigned),
        "ambiguous_models": ambiguous,
        "queries": {
            "historical": len(historical),
            "screenshot": len(screenshots),
            "catalog": len(structural),
        },
        "dropped_historical": dropped,
        "pages": {
            "ready": sum(1 for page in pages.values() if page.get("status") == "ready"),
            "unavailable": len(unavailable),
            "ambiguous": len(ambiguous_pages),
        },
        "splits": {
            split: sum(1 for row in assigned if row.get("split") == split)
            for split in sorted({str(row.get("split")) for row in assigned})
        },
    }
    args.out.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.out / "manifest.jsonl", assigned)
    write_jsonl(args.out / "queries.jsonl", queries)
    write_jsonl(args.out / "dropped.jsonl", dropped)
    write_json(args.out / "pages.json", {"pages": pages, "unavailable": unavailable, "ambiguous": ambiguous_pages})
    write_json(args.out / "report.json", report)
    report["out"] = str(args.out)
    return report


def main(argv: list[str] | None = None) -> int:
    report = run(argv)
    print(
        json.dumps(
            {
                "dataset_version": report["dataset_version"],
                "out": report["out"],
                "splits": report["splits"],
                "validation": report["validation"]["count"],
                "holdout_preserved": report["holdout"]["preserved"],
                "leakage": report["leakage"],
                "queries": report["queries"],
                "pages": report["pages"],
                "dropped_historical": len(report["dropped_historical"]),
            },
            indent=2,
        )
    )
    return 1 if report["leakage"] or not report["holdout"]["preserved"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
