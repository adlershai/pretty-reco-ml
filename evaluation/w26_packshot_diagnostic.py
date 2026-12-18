"""Controlled Winter 2026 packshot diagnostic on a frozen restricted index.

Usage:
    python -m evaluation.w26_packshot_diagnostic
    python -m evaluation.w26_packshot_diagnostic --images local/outputs/w26_packshots/files
    python -m evaluation.w26_packshot_diagnostic --models C:\\Users\\LENOVO\\Desktop\\models.txt

Reads existing SigLIP rows. Does not write embeddings or the production index.
Direct search does not use customer-image preprocessing. The preprocessing runs
pass the same restricted reference set, with run B's exclusions already removed,
so crop selection cannot see the query view.
"""

from __future__ import annotations

import argparse
import json
from html import escape
from pathlib import Path
from typing import Any

import requests

import numpy as np
from PIL import Image

from data.config import LOCAL_ROOT, load_dotenv
from data.db_client import DbApiClient
from data.prepare_metric_catalog import load_embedding_keys
from embeddings.catalog_index import (
    CACHE_DIR,
    CatalogIndex,
    load_catalog_cache,
    load_models_by_id,
)
from embeddings.isolate import crop_image
from embeddings.match_image import match_image
from embeddings.vision_encoder import SIGLIP_MODEL_ID, VisionEncoder
from embeddings.worker import configure_logging, decode_image, download_image_bytes, sha256_hex
from evaluation.image_match import IMAGE_BASE, CatalogImage, aggregate_models_max, rank_catalog_images
from evaluation.w26_packshot import (
    INDEX_VIEWS,
    cdn_filenames,
    choose_cdn_file,
    duplicate_groups,
    exclude_reference,
    model_still_present,
    parse_packshot_name,
    rank_of_model,
    read_model_list,
    reconcile_model,
    reference_keys,
    summarize_runs,
    view_filename,
    is_tie,
)

DEFAULT_IMAGES = LOCAL_ROOT / "outputs" / "w26_packshots" / "files"
DEFAULT_OUT = LOCAL_ROOT / "outputs" / "recognition_eval" / "w26_packshot"
CDN_IMAGES = LOCAL_ROOT / "outputs" / "w26_packshots" / "cdn"
CDN_OUT = LOCAL_ROOT / "outputs" / "recognition_eval" / "w26_packshot_cdn"
DET_OUT = LOCAL_ROOT / "outputs" / "recognition_eval" / "w26_packshot_cdn_det"
CDN_VIEWS = ("main", "pers", "side", "det")
EXTRA_VIEWS = ("det", "onfeet", "inspiration")
TOP = 10


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Winter 2026 restricted-index packshot diagnostic")
    parser.add_argument("--images", type=Path, default=DEFAULT_IMAGES)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--models", type=Path, help="Collection model list. Images are downloaded from the CDN.")
    parser.add_argument(
        "--only-views",
        default="",
        help="Score only these views, for example onfeet,inspiration. Indexed runs are left as they are.",
    )
    parser.add_argument(
        "--index-det",
        action="store_true",
        help="Encode detail JPEGs into this test index. Does not write the live catalog.",
    )
    return parser.parse_args(argv)


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def list_images(folder: Path) -> list[Path]:
    return sorted(
        path for path in folder.iterdir() if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
    )


def fetch_cdn_images(
    codes: list[str],
    model_ids: dict[str, int],
    stored_hashes: dict[tuple[int, str], str],
    folder: Path,
    views: tuple[str, ...] = CDN_VIEWS,
    reset: bool = True,
) -> list[dict[str, Any]]:
    """Save one CDN JPEG per listed model and view. The filename keeps the listed code."""
    folder.mkdir(parents=True, exist_ok=True)
    if reset:
        for path in list_images(folder):
            path.unlink()
    session = requests.Session()
    report: list[dict[str, Any]] = []
    for index, code in enumerate(codes, start=1):
        model_id = model_ids.get(code)
        if model_id is None:
            report.append({"model": code, "view": "", "status": "unknown_model"})
            print(f"cdn {index}/{len(codes)} {code} unknown model", flush=True)
            continue
        saved = 0
        for view in views:
            stored = stored_hashes.get((int(model_id), view), "")
            found: list[dict[str, str]] = []
            payloads: dict[str, bytes] = {}
            for name in cdn_filenames(code, view):
                url = f"{IMAGE_BASE}/{name}"
                try:
                    data = download_image_bytes(url, session)
                except FileNotFoundError:
                    continue
                digest = sha256_hex(data)
                found.append({"name": name, "sha256": digest, "url": url})
                payloads[name] = data
                if stored and digest == stored:
                    break
            chosen = choose_cdn_file(found, stored)
            dest = folder / view_filename(code, view)
            if chosen is None:
                if dest.exists():
                    dest.unlink()
                report.append(
                    {
                        "model": code,
                        "model_id": int(model_id),
                        "view": view,
                        "status": "missing",
                        "stored_image_hash": stored,
                    }
                )
                continue
            dest.write_bytes(payloads[chosen["name"]])
            saved += 1
            report.append(
                {
                    "model": code,
                    "model_id": int(model_id),
                    "view": view,
                    "status": "saved",
                    "file": dest.name,
                    "source_name": chosen["name"],
                    "source_url": chosen["url"],
                    "reason": chosen["reason"],
                    "sha256": chosen["sha256"],
                    "stored_image_hash": stored,
                    "hash_match": bool(stored) and chosen["sha256"] == stored,
                }
            )
        print(f"cdn {index}/{len(codes)} {code} saved {saved}", flush=True)
    return report


def embed_detail_views(rows: list[dict[str, Any]], encoder: VisionEncoder) -> list[CatalogImage]:
    """Encode local detail files for this test. The live catalog is not written."""
    selected = [row for row in rows if row.get("view") == "det" and row.get("match_model_id") is not None]
    built: list[CatalogImage] = []
    batch = 16
    for start in range(0, len(selected), batch):
        chunk = selected[start : start + batch]
        images = [decode_image(Path(row["path"]).read_bytes()) for row in chunk]
        vectors = encoder.encode_batch(images)
        for row, vector in zip(chunk, vectors, strict=True):
            built.append(
                CatalogImage(
                    model=str(row["match_model"]),
                    image_type="det",
                    embedding=np.asarray(vector, dtype=np.float32),
                    model_id=int(row["match_model_id"]),
                    embedding_model=encoder.embedding_model,
                    embedding_dimension=int(vector.shape[0]),
                    image_hash=str(row["sha256"]),
                )
            )
        print(f"det embeddings {min(start + batch, len(selected))}/{len(selected)}", flush=True)
    return built


def load_reference(model_ids: set[int], db_keys: set[tuple[int, str]]) -> list[CatalogImage]:
    cached = load_catalog_cache("table", SIGLIP_MODEL_ID)
    if not cached:
        raise RuntimeError(f"catalog cache is missing under {CACHE_DIR}")
    allowed = reference_keys(db_keys, model_ids=model_ids)
    return [
        row
        for row in cached
        if row.model_id is not None and (int(row.model_id), str(row.image_type)) in allowed
    ]


def row_record(row: CatalogImage) -> dict[str, Any]:
    return {
        "model_id": int(row.model_id or 0),
        "model": row.model,
        "view": row.image_type,
        "image_hash": row.image_hash or "",
        "row_id": row.row_id,
    }


def rank_models(vector: np.ndarray, rows: list[CatalogImage]) -> list[dict[str, Any]]:
    if not rows:
        return []
    models = aggregate_models_max(rank_catalog_images(vector, rows))[:TOP]
    return [
        {
            "rank": hit.rank,
            "model_id": hit.model_id,
            "model": hit.model,
            "score": round(float(hit.model_score), 6),
            "view": hit.best_image_type,
        }
        for hit in models
    ]


def exact_similarity(vector: np.ndarray, rows: list[CatalogImage], model_id: int, view: str) -> float | None:
    for row in rows:
        if int(row.model_id or 0) == int(model_id) and row.image_type == view:
            return round(float(np.dot(vector, row.embedding)), 6)
    return None


def direct_query(
    *,
    vector: np.ndarray,
    rows: list[CatalogImage],
    model_id: int,
    view: str,
    stored_hash: str,
    file_hash: str,
    exclude: bool,
    require_view: bool = True,
) -> dict[str, Any]:
    records = [row_record(row) for row in rows]
    if exclude:
        kept_records = exclude_reference(
            records,
            model_id=model_id,
            view=view,
            stored_hash=stored_hash,
            file_hash=file_hash,
        )
        kept_ids = {(int(row["model_id"]), row["view"]) for row in kept_records}
        used = [row for row in rows if (int(row.model_id or 0), row.image_type) in kept_ids]
        eligible = model_still_present(kept_records, model_id)
        reason = None if eligible else "no_other_reference_view"
    else:
        used = rows
        if require_view:
            eligible = any(int(row.model_id or 0) == int(model_id) and row.image_type == view for row in rows)
            reason = None if eligible else "missing_stored_view"
        else:
            eligible = any(int(row.model_id or 0) == int(model_id) for row in rows)
            reason = None if eligible else "model_not_in_reference"
    ranked = rank_models(vector, used)
    return {
        "eligible": eligible,
        "reason": reason,
        "rank": rank_of_model(ranked, model_id) if eligible else None,
        "tie": is_tie(ranked) if eligible else False,
        "exact_view_similarity": exact_similarity(vector, rows, model_id, view),
        "candidates": ranked,
        "reference_rows": len(used),
    }


def preprocess_query(
    image: Image.Image,
    encoder: VisionEncoder,
    rows: list[CatalogImage],
    *,
    model_id: int,
    view: str,
    stored_hash: str,
    file_hash: str,
    exclude: bool,
    require_view: bool = True,
) -> dict[str, Any]:
    records = [row_record(row) for row in rows]
    if exclude:
        kept_records = exclude_reference(
            records,
            model_id=model_id,
            view=view,
            stored_hash=stored_hash,
            file_hash=file_hash,
        )
        kept_ids = {(int(row["model_id"]), row["view"]) for row in kept_records}
        used = [row for row in rows if (int(row.model_id or 0), row.image_type) in kept_ids]
        eligible = model_still_present(kept_records, model_id)
        reason = None if eligible else "no_other_reference_view"
    else:
        used = rows
        if require_view:
            eligible = any(int(row.model_id or 0) == int(model_id) and row.image_type == view for row in rows)
            reason = None if eligible else "missing_stored_view"
        else:
            eligible = any(int(row.model_id or 0) == int(model_id) for row in rows)
            reason = None if eligible else "model_not_in_reference"
    catalog = CatalogIndex.from_rows(used, embedding_model=SIGLIP_MODEL_ID)
    result = match_image(image, encoder, catalog, top=TOP)
    ranked = [
        {
            "rank": hit.rank,
            "model_id": hit.model_id,
            "model": hit.model,
            "score": round(float(hit.model_score), 6),
            "view": hit.best_image_type,
        }
        for hit in result.candidates
    ]
    return {
        "eligible": eligible,
        "reason": reason,
        "rank": rank_of_model(ranked, model_id) if eligible else None,
        "tie": is_tie(ranked) if eligible else False,
        "candidates": ranked,
        "reference_rows": len(used),
        "image_kind": result.image_kind,
        "relevance": result.relevance,
        "shoe_isolated": result.shoe_isolated,
        "crop": result.crop.as_list(),
        "crop_reason": result.crop.reason,
        "scores": {key: round(float(value), 6) for key, value in result.scores.items() if value is not None},
        "crop_box": result.crop,
    }


def save_failure_images(
    out_dir: Path,
    query_id: str,
    image: Image.Image,
    crop_box: Any,
    candidates: list[dict[str, Any]],
    files_by_key: dict[tuple[str, str], Path],
) -> dict[str, str]:
    folder = out_dir / "failures" / query_id.replace(":", "_")
    folder.mkdir(parents=True, exist_ok=True)
    image.convert("RGB").save(folder / "query.jpg", quality=85)
    paths = {"query": f"failures/{query_id.replace(':', '_')}/query.jpg"}
    if crop_box is not None:
        crop_image(image, crop_box).convert("RGB").save(folder / "crop.jpg", quality=85)
        paths["crop"] = f"failures/{query_id.replace(':', '_')}/crop.jpg"
    saved = []
    for candidate in candidates[:3]:
        key = (str(candidate.get("model") or ""), str(candidate.get("view") or "main"))
        source = files_by_key.get(key) or files_by_key.get((key[0], "main"))
        if source is None:
            continue
        dest_name = f"top{candidate['rank']}.jpg"
        Image.open(source).convert("RGB").save(folder / dest_name, quality=85)
        saved.append(f"failures/{query_id.replace(':', '_')}/{dest_name}")
    paths["candidates"] = saved
    return paths


def write_html(path: Path, failures: list[dict[str, Any]]) -> None:
    cards = []
    for row in failures:
        images = row.get("images") or {}
        query = images.get("query") or ""
        crop = images.get("crop") or ""
        thumbs = []
        if query:
            thumbs.append(f'<figure><img src="{escape(query)}"/><figcaption>query</figcaption></figure>')
        if crop:
            thumbs.append(f'<figure><img src="{escape(crop)}"/><figcaption>crop</figcaption></figure>')
        for src in images.get("candidates") or []:
            thumbs.append(f'<figure><img src="{escape(src)}"/><figcaption>candidate</figcaption></figure>')
        top = ", ".join(
            f"{item['rank']}. {item['model']} {item['score']}" for item in (row.get("candidates") or [])[:5]
        )
        cards.append(
            "<section>"
            f"<h2>{escape(str(row.get('query_id')))} rank {escape(str(row.get('rank')))}</h2>"
            f"<p>{escape(str(row.get('model')))} {escape(str(row.get('view')))} "
            f"exact {escape(str(row.get('exact_view_similarity')))} "
            f"kind {escape(str(row.get('image_kind') or ''))}</p>"
            f"<p>{escape(top)}</p>"
            f"<div class='row'>{''.join(thumbs)}</div>"
            "</section>"
        )
    html = (
        "<!DOCTYPE html><html><head><meta charset='utf-8'><title>W26 packshot failures</title>"
        "<style>body{font-family:sans-serif} .row{display:flex;gap:12px;flex-wrap:wrap}"
        "img{width:180px;height:180px;object-fit:contain;background:#f3f3f3}</style></head><body>"
        f"<h1>Failed packshot queries ({len(failures)})</h1>"
        + "".join(cards)
        + "</body></html>"
    )
    path.write_text(html, encoding="utf-8")


def build_manifest(folder: Path, models_by_code: dict[str, int]) -> tuple[list[dict[str, Any]], dict[str, str]]:
    hashes: dict[str, str] = {}
    parsed = []
    for path in list_images(folder):
        digest = sha256_hex(path.read_bytes())
        hashes[path.name] = digest
        item = parse_packshot_name(path.name)
        match = reconcile_model(item["model_code"], models_by_code) if item["recognized"] else {
            "status": "unrecognized",
            "model": "",
            "model_id": None,
            "matches": [],
        }
        parsed.append({**item, "sha256": digest, "path": str(path), **{f"match_{key}": value for key, value in match.items()}})
    return parsed, hashes


def run(argv: list[str] | None = None) -> dict[str, Any]:
    args = parse_args(argv)
    configure_logging()
    load_dotenv()
    if args.models:
        if args.images.resolve() == DEFAULT_IMAGES.resolve():
            args.images = CDN_IMAGES
        if args.out.resolve() == DEFAULT_OUT.resolve():
            args.out = DET_OUT if args.index_det else CDN_OUT
    client = DbApiClient()
    models_by_id = load_models_by_id(client)
    models_by_code = {code: model_id for model_id, code in models_by_id.items()}
    cdn_fetch: list[dict[str, Any]] = []
    if args.models:
        listed = read_model_list(args.models)
        cached = load_catalog_cache("table", SIGLIP_MODEL_ID)
        if not cached:
            raise RuntimeError(f"catalog cache is missing under {CACHE_DIR}")
        stored_hashes = {
            (int(row.model_id), str(row.image_type)): row.image_hash or ""
            for row in cached
            if row.model_id is not None
        }
        only_views = [part.strip() for part in str(args.only_views or "").split(",") if part.strip()]
        cdn_fetch = fetch_cdn_images(
            listed,
            models_by_code,
            stored_hashes,
            args.images,
            views=tuple(only_views) if only_views else CDN_VIEWS + ("onfeet", "inspiration"),
            reset=not only_views,
        )
        allowed = set(listed)
        models_by_code = {code: model_id for code, model_id in models_by_code.items() if code in allowed}
    if not args.images.is_dir():
        raise RuntimeError(f"packshot folder is missing: {args.images}")
    files, hashes = build_manifest(args.images, models_by_code)
    resolved = [
        row for row in files
        if row["recognized"] and row["match_status"] in {"exact", "alias"} and row["match_model_id"] is not None
    ]
    frozen_ids = {int(row["match_model_id"]) for row in resolved}
    db_pairs = load_embedding_keys(client, sorted(frozen_ids)) if frozen_ids else []
    db_keys = {(int(model_id), str(view)) for model_id, view in db_pairs}
    reference = load_reference(frozen_ids, db_keys)
    indexed_views = INDEX_VIEWS + (("det",) if args.index_det else ())
    encoder = VisionEncoder()
    det_added: list[CatalogImage] = []
    if args.index_det:
        det_added = embed_detail_views(resolved, encoder)
        reference = list(reference) + det_added
    reference_records = [row_record(row) for row in reference]
    det_in_reference = [row for row in reference_records if row["view"] == "det"]
    stored_by_key = {(int(row.model_id or 0), row.image_type): row for row in reference}
    files_by_key = {
        (str(row["match_model"]), str(row["view"])): Path(row["path"])
        for row in resolved
        if row["view"] in indexed_views or row["view"] in EXTRA_VIEWS
    }
    hash_differences = []
    missing_stored = []
    for row in resolved:
        if row["view"] not in indexed_views:
            continue
        key = (int(row["match_model_id"]), row["view"])
        stored = stored_by_key.get(key)
        if stored is None:
            missing_stored.append({"file": row["file"], "model_id": key[0], "view": row["view"]})
            continue
        if (stored.image_hash or "") and stored.image_hash != row["sha256"]:
            hash_differences.append(
                {
                    "file": row["file"],
                    "model": row["match_model"],
                    "model_id": key[0],
                    "view": row["view"],
                    "file_sha256": row["sha256"],
                    "stored_image_hash": stored.image_hash,
                }
            )
    results = []
    failures = []
    only_views = [part.strip() for part in str(args.only_views or "").split(",") if part.strip()]
    indexed_queries = [] if only_views else [row for row in resolved if row["view"] in indexed_views]
    extra_queries = [
        row
        for row in resolved
        if row["view"] not in indexed_views
        and row["view"] in EXTRA_VIEWS
        and (not only_views or row["view"] in only_views)
    ]
    total = len(indexed_queries) * 2 + len(extra_queries)
    done = 0
    for row in indexed_queries + extra_queries:
        image = decode_image(Path(row["path"]).read_bytes())
        vector = encoder.encode(image)
        model_id = int(row["match_model_id"])
        view = str(row["view"])
        stored = stored_by_key.get((model_id, view))
        stored_hash = stored.image_hash if stored is not None and stored.image_hash else ""
        runs = [("A", False), ("B", True)] if view in indexed_views else [(view, False)]
        for run_name, exclude in runs:
            direct = direct_query(
                vector=vector,
                rows=reference,
                model_id=model_id,
                view=view,
                stored_hash=stored_hash,
                file_hash=row["sha256"],
                exclude=exclude,
                require_view=view in indexed_views,
            )
            processed = preprocess_query(
                image,
                encoder,
                reference,
                model_id=model_id,
                view=view,
                stored_hash=stored_hash,
                file_hash=row["sha256"],
                exclude=exclude,
                require_view=view in indexed_views,
            )
            for kind, outcome in (("direct", direct), ("preprocess", processed)):
                full_name = f"{run_name}-{kind}"
                record = {
                    "query_id": f"{full_name}:{row['file']}",
                    "run": full_name,
                    "file": row["file"],
                    "model": row["match_model"],
                    "model_id": model_id,
                    "view": view,
                    "match_status": row["match_status"],
                    "file_sha256": row["sha256"],
                    "stored_image_hash": stored_hash,
                    "eligible": outcome["eligible"],
                    "reason": outcome.get("reason"),
                    "rank": outcome["rank"],
                    "tie": outcome["tie"],
                    "exact_view_similarity": direct["exact_view_similarity"],
                    "candidates": outcome["candidates"],
                    "image_kind": outcome.get("image_kind"),
                    "relevance": outcome.get("relevance"),
                    "shoe_isolated": outcome.get("shoe_isolated"),
                    "crop": outcome.get("crop"),
                    "crop_reason": outcome.get("crop_reason"),
                    "scores": outcome.get("scores"),
                    "paired_direct_rank": direct["rank"],
                }
                results.append(record)
                failed = record["eligible"] and record["rank"] != 1
                if failed or (record["eligible"] and record["tie"]):
                    images = save_failure_images(
                        args.out,
                        record["query_id"],
                        image,
                        outcome.get("crop_box"),
                        outcome["candidates"],
                        files_by_key,
                    )
                    failures.append({**record, "images": images})
            done += 1
            if done == total or done % 25 == 0:
                print(f"packshots {done}/{total}", flush=True)
    if only_views:
        previous_results = args.out / "results.jsonl"
        if previous_results.exists():
            kept = []
            for line in previous_results.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                if str(row.get("view")) not in only_views:
                    kept.append(row)
            results = kept + results
    manifest_rows = []
    for row in files:
        manifest_rows.append(
            {
                "file": row["file"],
                "model_code": row["model_code"],
                "view": row["view"],
                "recognized": row["recognized"],
                "sha256": row["sha256"],
                "match_status": row["match_status"],
                "model": row["match_model"],
                "model_id": row["match_model_id"],
                "matches": row["match_matches"],
            }
        )
    report = {
        "images": str(args.images),
        "files": len(files),
        "distinct_models": len({row["model_code"] for row in files if row["recognized"]}),
        "views": {
            view: sum(1 for row in files if row["view"] == view)
            for view in ("main", "pers", "side", "det", "onfeet", "inspiration")
        },
        "match_status": {
            status: sum(1 for row in files if row["match_status"] == status)
            for status in sorted({row["match_status"] for row in files})
        },
        "frozen_model_ids": sorted(frozen_ids),
        "reference_rows": len(reference_records),
        "det_rows_in_reference": det_in_reference,
        "duplicate_files": duplicate_groups((row["file"], row["sha256"]) for row in files),
        "duplicate_stored_hashes": duplicate_groups(
            (f"{row['model']}:{row['view']}", row["image_hash"]) for row in reference_records
        ),
        "missing_stored_views": missing_stored,
        "hash_differences": hash_differences,
        "crop_selection": (
            "Customer-image crop selection searched only the restricted reference rows. "
            "Run B removed the query view and identical stored hashes before crop selection."
        ),
        "production_index_modified": False,
        "det_embeddings_added": len(det_added),
        "det_embeddings_persisted": False,
        "cdn_fetch": {
            "models": len({row["model"] for row in cdn_fetch}) if cdn_fetch else 0,
            "saved": sum(1 for row in cdn_fetch if row.get("status") == "saved"),
            "hash_match": sum(1 for row in cdn_fetch if row.get("hash_match")),
            "saved_hash_differs": sum(
                1 for row in cdn_fetch if row.get("status") == "saved" and not row.get("hash_match")
            ),
            "missing": sum(1 for row in cdn_fetch if row.get("status") == "missing"),
            "unknown_model": sum(1 for row in cdn_fetch if row.get("status") == "unknown_model"),
            "underscore_filename": sum(
                1
                for row in cdn_fetch
                if row.get("status") == "saved" and row.get("source_name") != row.get("file")
            ),
        },
        "metrics": summarize_runs(results),
        "failure_count": sum(1 for row in results if row.get("eligible") and row.get("rank") != 1),
    }
    if only_views and (args.out / "report.json").exists():
        previous_report = json.loads((args.out / "report.json").read_text(encoding="utf-8"))
        report["extra_fetch"] = report.pop("cdn_fetch")
        report["cdn_fetch"] = previous_report.get("cdn_fetch", {})
    args.out.mkdir(parents=True, exist_ok=True)
    if cdn_fetch:
        fetch_name = "cdn_fetch_extra.jsonl" if only_views else "cdn_fetch.jsonl"
        write_jsonl(args.out / fetch_name, cdn_fetch)
    write_jsonl(args.out / "manifest.jsonl", manifest_rows)
    write_json(args.out / "reference.json", reference_records)
    write_jsonl(args.out / "results.jsonl", results)
    write_json(args.out / "report.json", report)
    if det_added:
        np.savez_compressed(
            args.out / "det_embeddings.npz",
            embeddings=np.stack([row.embedding for row in det_added]),
        )
        write_json(args.out / "det_embeddings.json", [row_record(row) for row in det_added])
    write_html(args.out / ("extra_failures.html" if only_views else "failures.html"), failures)
    report["out"] = str(args.out)
    return report


def main(argv: list[str] | None = None) -> int:
    report = run(argv)
    metrics = {
        key: {
            "eligible": value["eligible"],
            "ineligible": value["ineligible"],
            "failures": value["failures"],
            "recall@1": value["recall@1"],
            "recall@10": value["recall@10"],
            "mrr": value["mrr"],
        }
        for key, value in report["metrics"].items()
    }
    print(
        json.dumps(
            {
                "out": report["out"],
                "files": report["files"],
                "models": report["distinct_models"],
                "reference_rows": report["reference_rows"],
                "det_in_reference": len(report["det_rows_in_reference"]),
                "det_embeddings_added": report["det_embeddings_added"],
                "hash_differences": len(report["hash_differences"]),
                "cdn_fetch": report["cdn_fetch"],
                "extra_fetch": report.get("extra_fetch"),
                "missing_stored_views": len(report["missing_stored_views"]),
                "failures": report["failure_count"],
                "metrics": metrics,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
