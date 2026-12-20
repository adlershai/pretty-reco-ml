"""Issue 31 diagnostic: frozen D on original catalog views of the 75 holdout models.

Usage:
    python -m evaluation.issue31_original_views

Uses original stored images with normal encoder preprocessing. No crop selection,
A comparison, GPT verifier, weight changes, retraining, or production changes.
"""

from __future__ import annotations

import argparse
import html
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import requests

from data.config import LOCAL_ROOT
from embeddings.catalog_index import load_catalog_index
from embeddings.vision_encoder import SIGLIP_MODEL_ID, VisionEncoder
from embeddings.worker import configure_logging, decode_image, download_image_bytes, sha256_hex
from evaluation.combined_similarity import CONFIGS, normalize_rows, project_matrix, rank_combined
from evaluation.image_match import catalog_image_url
from evaluation.issue28_cycle1 import (
    CHECKPOINT_SHA256,
    load_projection,
    write_json,
    write_jsonl,
)
from evaluation.negative_review import load_jsonl
from evaluation.w26_packshot import cdn_filenames

OUT_DIR = LOCAL_ROOT / "outputs" / "recognition_eval" / "issue31"
FROZEN_D_PATH = LOCAL_ROOT / "outputs" / "recognition_eval" / "issue28_cycle1" / "frozen_d.json"
IMAGE_DIR = OUT_DIR / "original_views"
INDEXED_VIEWS = ("main", "side", "pers", "det")
EXTRA_VIEWS = ("onfeet", "inspiration")
ALL_VIEWS = INDEXED_VIEWS + EXTRA_VIEWS
VIEW_LABELS = {
    "main": "Main",
    "side": "Side",
    "pers": "Perspective",
    "det": "Detail",
    "onfeet": "On-feet",
    "inspiration": "Inspiration",
}
IMAGE_BASE = "https://media.adler.co.il/app/products"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Score frozen D on original holdout catalog views")
    parser.add_argument("--frozen-d", type=Path, default=FROZEN_D_PATH)
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    parser.add_argument("--workers", type=int, default=8)
    return parser.parse_args(argv)


def catalog_rows_by_model(catalog: Any) -> dict[int, dict[str, Any]]:
    grouped: dict[int, dict[str, Any]] = {}
    for row in catalog.rows:
        if row.model_id is None:
            continue
        grouped.setdefault(int(row.model_id), {})[str(row.image_type)] = row
    return grouped


def download_view(
    session: requests.Session,
    model: str,
    view: str,
    stored_hash: str,
    source_url: str,
) -> dict[str, Any]:
    names = []
    if source_url:
        names.append(source_url.rsplit("/", 1)[-1])
    for name in cdn_filenames(model, view):
        if name not in names:
            names.append(name)
    found: list[dict[str, Any]] = []
    for name in names:
        url = f"{IMAGE_BASE}/{name}"
        try:
            data = download_image_bytes(url, session)
            decode_image(data)
        except (OSError, ValueError, requests.RequestException):
            continue
        digest = sha256_hex(data)
        found.append({"url": url, "filename": name, "bytes": data, "sha256": digest})
        if stored_hash and digest == stored_hash:
            break
    if not found:
        return {"available": False, "view": view}
    chosen = next((item for item in found if stored_hash and item["sha256"] == stored_hash), found[0])
    return {
        "available": True,
        "view": view,
        "url": chosen["url"],
        "filename": chosen["filename"],
        "bytes": chosen["bytes"],
        "sha256": chosen["sha256"],
        "hash_match": bool(stored_hash) and chosen["sha256"] == stored_hash,
    }


def fetch_queries(
    queries: list[dict[str, Any]],
    catalog_by_model: dict[int, dict[str, Any]],
    image_dir: Path,
    workers: int,
) -> list[dict[str, Any]]:
    image_dir.mkdir(parents=True, exist_ok=True)
    jobs = []
    for query in queries:
        model_id = int(query["model_id"])
        model = str(query["model"])
        stored = catalog_by_model.get(model_id) or {}
        for view in ALL_VIEWS:
            row = stored.get(view)
            jobs.append(
                {
                    "query": query,
                    "model_id": model_id,
                    "model": model,
                    "view": view,
                    "stored_hash": "" if row is None else str(row.image_hash or ""),
                    "source_url": "" if row is None else str(row.source_url or ""),
                    "indexed": view in INDEXED_VIEWS and row is not None,
                }
            )

    def run_job(job: dict[str, Any]) -> dict[str, Any]:
        session = requests.Session()
        fetched = download_view(
            session,
            job["model"],
            job["view"],
            job["stored_hash"],
            job["source_url"],
        )
        record = {
            "query_id": f"{job['query']['query_id']}:{job['view']}",
            "holdout_query_id": job["query"]["query_id"],
            "model": job["model"],
            "model_id": job["model_id"],
            "category": job["query"].get("category"),
            "toe_shape": job["query"].get("toe_shape"),
            "view": job["view"],
            "indexed": job["indexed"],
            "available": bool(fetched.get("available")),
            "stored_image_hash": job["stored_hash"],
        }
        if not fetched.get("available"):
            return record
        dest = image_dir / f"{job['model_id']}_{job['view']}.jpg"
        dest.write_bytes(fetched["bytes"])
        record.update(
            {
                "image_path": str(dest),
                "image_url": fetched["url"],
                "image_sha256": fetched["sha256"],
                "hash_match": fetched.get("hash_match"),
            }
        )
        return record

    records: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = [pool.submit(run_job, job) for job in jobs]
        for index, future in enumerate(as_completed(futures), start=1):
            records.append(future.result())
            if index == len(futures) or index % 50 == 0:
                print(f"download {index}/{len(futures)}", flush=True)
    order = {(str(query["query_id"]), view): index for index, query in enumerate(queries) for view in ALL_VIEWS}
    records.sort(key=lambda row: order[(str(row["holdout_query_id"]), str(row["view"]))])
    return records


def excluded_gallery(
    catalog: Any,
    visual_matrix: np.ndarray,
    category_matrix: np.ndarray,
    toe_matrix: np.ndarray,
    *,
    model_id: int,
    view: str,
    file_hash: str,
    stored_hash: str,
) -> tuple[list[Any], np.ndarray, np.ndarray, np.ndarray]:
    keep = []
    digests = {text for text in (file_hash, stored_hash) if text}
    for index, row in enumerate(catalog.rows):
        same_view = row.model_id == model_id and str(row.image_type) == view
        digest = str(row.image_hash or "").strip()
        same_image = bool(digest) and digest in digests
        if same_view or same_image:
            continue
        keep.append(index)
    if not keep:
        raise RuntimeError("self-exclusion removed the whole gallery")
    selected = np.asarray(keep, dtype=np.int32)
    return (
        [catalog.rows[index] for index in keep],
        visual_matrix[selected],
        category_matrix[selected],
        toe_matrix[selected],
    )


def rank_of(hits: list[Any], expected: str) -> tuple[int | None, Any]:
    for hit in hits:
        if hit.model == expected:
            return hit.rank, hit
    return None, None


def top_payload(hits: list[Any]) -> dict[str, Any]:
    if not hits:
        return {}
    hit = hits[0]
    return {"model": hit.model, "image_type": hit.image_type, "rank": hit.rank}


def score_records(
    records: list[dict[str, Any]],
    *,
    encoder: VisionEncoder,
    catalog: Any,
    visual_matrix: np.ndarray,
    category_matrix: np.ndarray,
    toe_matrix: np.ndarray,
    category_model: Any,
    toe_model: Any,
) -> list[dict[str, Any]]:
    scored = []
    available = [row for row in records if row.get("available")]
    for index, row in enumerate(available, start=1):
        image = decode_image(Path(str(row["image_path"])).read_bytes())
        query_visual = normalize_rows(encoder.encode_batch([image])[0])
        query_category = project_matrix(category_model, query_visual)
        query_toe = project_matrix(toe_model, query_visual)
        hits = rank_combined(
            query_visual,
            query_category,
            query_toe,
            catalog.rows,
            visual_matrix,
            category_matrix,
            toe_matrix,
            CONFIGS["D"],
        )
        rank, winning = rank_of(hits, str(row["model"]))
        result = {
            **{key: value for key, value in row.items() if key != "bytes"},
            "rank": rank,
            "winning_view": None if winning is None else winning.image_type,
            "top1": top_payload(hits),
            "preprocessing": "encoder",
            "crop_selection": False,
        }
        if row.get("indexed"):
            kept_rows, kept_visual, kept_category, kept_toe = excluded_gallery(
                catalog,
                visual_matrix,
                category_matrix,
                toe_matrix,
                model_id=int(row["model_id"]),
                view=str(row["view"]),
                file_hash=str(row.get("image_sha256") or ""),
                stored_hash=str(row.get("stored_image_hash") or ""),
            )
            excluded_hits = rank_combined(
                query_visual,
                query_category,
                query_toe,
                kept_rows,
                kept_visual,
                kept_category,
                kept_toe,
                CONFIGS["D"],
            )
            excluded_rank, excluded_winning = rank_of(excluded_hits, str(row["model"]))
            result["rank_self_excluded"] = excluded_rank
            result["winning_view_self_excluded"] = None if excluded_winning is None else excluded_winning.image_type
            result["top1_self_excluded"] = top_payload(excluded_hits)
            result["gallery_images_self_excluded"] = len(kept_rows)
        scored.append(result)
        if index == len(available) or index % 10 == 0:
            print(f"score {index}/{len(available)}", flush=True)
    by_id = {str(row["query_id"]): row for row in scored}
    merged = []
    for row in records:
        merged.append(by_id.get(str(row["query_id"]), row))
    return merged


def coverage_by_view(records: list[dict[str, Any]]) -> dict[str, Any]:
    coverage = {}
    for view in ALL_VIEWS:
        rows = [row for row in records if row.get("view") == view]
        available = [row for row in rows if row.get("available")]
        coverage[view] = {
            "label": VIEW_LABELS[view],
            "models": len(rows),
            "available": len(available),
            "unavailable": len(rows) - len(available),
            "indexed": view in INDEXED_VIEWS,
            "hash_match": sum(1 for row in available if row.get("hash_match")),
        }
    return coverage


def rank_class(rank: Any) -> str:
    try:
        value = int(rank)
    except (TypeError, ValueError):
        return "miss"
    return "hit" if 1 <= value <= 10 else "miss"


def rank_html(label: str, rank: Any) -> str:
    text = "none" if rank is None or rank == "" else str(rank)
    return f'<p class="rank {rank_class(rank)}">{html.escape(label)} {html.escape(text)}</p>'


def result_image(model: str, view: str) -> str:
    if not model:
        return ""
    image = catalog_image_url(model, view or "main")
    fallback = catalog_image_url(model, "main")
    return (
        f'<img src="{html.escape(image)}" alt="{html.escape(model)}" '
        f'onerror="this.onerror=null;this.src=\'{html.escape(fallback)}\'">'
        f"<p>{html.escape(model)}</p>"
    )


def view_cell(row: dict[str, Any] | None, html_dir: Path) -> str:
    if not row or not row.get("available"):
        return "<p>Unavailable</p>"
    path = Path(str(row.get("image_path") or ""))
    try:
        src = path.resolve().relative_to(html_dir.resolve()).as_posix()
    except ValueError:
        src = Path("original_views", path.name).as_posix()
    top = row.get("top1") or {}
    parts = [
        f'<img src="{html.escape(src)}" alt="{html.escape(str(row.get("query_id") or ""))}">',
        "<p>Top-1</p>",
        result_image(str(top.get("model") or ""), str(top.get("image_type") or "main")),
    ]
    if row.get("indexed"):
        parts.append(rank_html("rank with reference", row.get("rank")))
        parts.append(rank_html("rank self-excluded", row.get("rank_self_excluded")))
        excluded_top = row.get("top1_self_excluded") or {}
        if excluded_top.get("model") and excluded_top.get("model") != top.get("model"):
            parts.append("<p>Top-1 self-excluded</p>")
            parts.append(result_image(str(excluded_top.get("model") or ""), str(excluded_top.get("image_type") or "main")))
    else:
        parts.append(rank_html("rank", row.get("rank")))
    return "".join(parts)


def render_html(
    queries: list[dict[str, Any]],
    records: list[dict[str, Any]],
    coverage: dict[str, Any],
    html_dir: Path,
) -> str:
    by_key = {(str(row["holdout_query_id"]), str(row["view"])): row for row in records}
    rows = []
    for query in queries:
        query_id = str(query["query_id"])
        cells = [
            "<td>"
            f"<p>{html.escape(str(query.get('model') or ''))}</p>"
            f"<p>{html.escape(str(query.get('category') or ''))}</p>"
            f"<p>{html.escape(str(query.get('toe_shape') or ''))}</p>"
            "</td>"
        ]
        for view in ALL_VIEWS:
            cells.append(f"<td>{view_cell(by_key.get((query_id, view)), html_dir)}</td>")
        rows.append("<tr>" + "".join(cells) + "</tr>")
    coverage_bits = ", ".join(
        f"{coverage[view]['label']} {coverage[view]['available']}/{coverage[view]['models']}" for view in ALL_VIEWS
    )
    headers = "".join(f"<th>{html.escape(VIEW_LABELS[view])}</th>" for view in ALL_VIEWS)
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Issue 31 original view diagnostic</title>
<style>
body {{ font-family: Georgia, serif; margin: 16px; color: #1c1c1c; background: #f7f5f2; }}
table {{ border-collapse: collapse; width: 100%; background: #fff; }}
th, td {{ border: 1px solid #ccc; padding: 12px; vertical-align: top; }}
th {{ background: #eee; text-align: left; }}
img {{ width: 220px; height: 220px; object-fit: contain; background: #f0f0f0; display: block; }}
p {{ margin: 8px 0 0; }}
.rank {{ font-weight: bold; }}
.hit {{ color: #0a7a28; }}
.miss {{ color: #b00020; }}
</style>
</head>
<body>
<h1>Issue 31 original view diagnostic</h1>
<p>Frozen D on original stored images of the 75 holdout models. No crop selection. Rank is green inside Top-10 and red otherwise.</p>
<p>Coverage: {html.escape(coverage_bits)}.</p>
<table>
<thead>
<tr><th>Our model</th>{headers}</tr>
</thead>
<tbody>
{''.join(rows)}
</tbody>
</table>
</body>
</html>
"""


def run(argv: list[str] | None = None) -> dict[str, Any]:
    args = parse_args(argv)
    configure_logging()
    frozen = json.loads(args.frozen_d.read_text(encoding="utf-8"))
    if frozen.get("selected") != "D" or frozen.get("weights") != CONFIGS["D"]:
        raise RuntimeError("original-view diagnostic requires frozen D weights")
    queries = load_jsonl(args.out / "holdout_queries.jsonl")
    if len(queries) != 75:
        raise RuntimeError(f"unexpected holdout size: {len(queries)}")
    catalog = load_catalog_index(refresh=False)
    gallery_views = sorted({str(row.image_type) for row in catalog.rows})
    if "onfeet" in gallery_views or "inspiration" in gallery_views:
        raise RuntimeError("gallery contains onfeet or inspiration")
    catalog_by_model = catalog_rows_by_model(catalog)
    missing_indexed = [
        f"{query['model']}:{view}"
        for query in queries
        for view in INDEXED_VIEWS
        if view not in (catalog_by_model.get(int(query["model_id"])) or {})
    ]
    if missing_indexed:
        raise RuntimeError(f"holdout models missing indexed views: {missing_indexed}")
    records = fetch_queries(queries, catalog_by_model, args.out / "original_views", args.workers)
    write_jsonl(args.out / "original_view_queries.jsonl", [{k: v for k, v in row.items() if k != "bytes"} for row in records])
    category_model = load_projection("sub_category")
    toe_model = load_projection("toe_shape")
    visual_matrix = normalize_rows(catalog.matrix)
    category_matrix = project_matrix(category_model, visual_matrix)
    toe_matrix = project_matrix(toe_model, visual_matrix)
    encoder = VisionEncoder()
    started = time.perf_counter()
    scored = score_records(
        records,
        encoder=encoder,
        catalog=catalog,
        visual_matrix=visual_matrix,
        category_matrix=category_matrix,
        toe_matrix=toe_matrix,
        category_model=category_model,
        toe_model=toe_model,
    )
    runtime = round(time.perf_counter() - started, 3)
    coverage = coverage_by_view(scored)
    html_path = args.out / "original_view_review.html"
    html_path.write_text(render_html(queries, scored, coverage, args.out), encoding="utf-8")
    report = {
        "selected": "D",
        "weights": CONFIGS["D"],
        "embedding_model": SIGLIP_MODEL_ID,
        "preprocessing": "encoder",
        "crop_selection": False,
        "gallery": {
            "images": catalog.image_count,
            "models": catalog.model_count,
            "views": gallery_views,
            "onfeet_indexed": False,
            "inspiration_indexed": False,
        },
        "projections": CHECKPOINT_SHA256,
        "runtime_seconds": runtime,
        "coverage": coverage,
        "html": str(html_path),
        "weights_changed_after_scoring": False,
        "production_ranking_changed": False,
    }
    write_jsonl(args.out / "original_view_D.jsonl", scored)
    write_json(args.out / "original_view_diagnostic.json", report)
    print(json.dumps({"html": str(html_path), "coverage": coverage, "runtime_seconds": runtime}, indent=2))
    return report


def main(argv: list[str] | None = None) -> int:
    run(argv)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
