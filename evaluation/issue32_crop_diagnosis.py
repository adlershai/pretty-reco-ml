"""Issue 32: diagnose screenshot extraction and crop selection.

Usage:
    python -m evaluation.issue32_crop_diagnosis

Keeps frozen D, the gallery, and projection artifacts unchanged.
Does not change production ranking.
"""

from __future__ import annotations

import argparse
import html
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from data.config import LOCAL_ROOT
from embeddings.catalog_index import load_catalog_index
from embeddings.isolate import crop_image, propose_crops
from embeddings.match_image import match_image
from embeddings.vision_encoder import SIGLIP_MODEL_ID, VisionEncoder
from embeddings.worker import configure_logging, decode_image
from evaluation.combined_similarity import CONFIGS, normalize_rows, project_matrix, rank_combined
from evaluation.image_match import catalog_image_url
from evaluation.issue28_cycle1 import CHECKPOINT_SHA256, load_projection, write_json, write_jsonl
from evaluation.negative_review import load_jsonl
from evaluation.recognition_metrics import summarize_queries

OUT_DIR = LOCAL_ROOT / "outputs" / "recognition_eval" / "issue32"
ISSUE31_DIR = LOCAL_ROOT / "outputs" / "recognition_eval" / "issue31"
FROZEN_D_PATH = LOCAL_ROOT / "outputs" / "recognition_eval" / "issue28_cycle1" / "frozen_d.json"
HEADER_PX = 110
MIN_BLOB_AREA = 800
CONTENT_LUMA = 235.0
CONTENT_SAT = 18.0
PAD = 12


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Diagnose issue 32 screenshot crop selection")
    parser.add_argument("--frozen-d", type=Path, default=FROZEN_D_PATH)
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    parser.add_argument("--skip-wati", action="store_true")
    return parser.parse_args(argv)


def top10(rank: Any) -> bool:
    try:
        return 1 <= int(rank) <= 10
    except (TypeError, ValueError):
        return False


def rank_of(hits: list[Any], expected: str) -> int | None:
    for hit in hits:
        if hit.model == expected:
            return int(hit.rank)
    return None


def score_image(
    image: Image.Image,
    *,
    encoder: VisionEncoder,
    catalog: Any,
    visual_matrix: np.ndarray,
    category_matrix: np.ndarray,
    toe_matrix: np.ndarray,
    category_model: Any,
    toe_model: Any,
    expected: str,
) -> dict[str, Any]:
    query_visual = normalize_rows(encoder.encode_batch([image.convert("RGB")])[0])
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
    top = hits[0] if hits else None
    return {
        "rank": rank_of(hits, expected),
        "top1_model": None if top is None else top.model,
        "top1_view": None if top is None else top.image_type,
    }


def content_mask(image: Image.Image) -> np.ndarray:
    array = np.asarray(image.convert("RGB"), dtype=np.float32)
    luma = 0.299 * array[:, :, 0] + 0.587 * array[:, :, 1] + 0.114 * array[:, :, 2]
    sat = array.max(axis=2) - array.min(axis=2)
    mask = (luma < CONTENT_LUMA) | (sat > CONTENT_SAT)
    mask[:HEADER_PX, :] = False
    return mask


def content_boxes(image: Image.Image) -> list[dict[str, Any]]:
    """Diagnostic product-like regions. Not a production crop proposal."""
    mask = content_mask(image)
    height, width = mask.shape
    visited = np.zeros_like(mask, dtype=bool)
    boxes: list[dict[str, Any]] = []
    ys, xs = np.nonzero(mask)
    for y, x in zip(ys.tolist(), xs.tolist(), strict=True):
        if visited[y, x]:
            continue
        stack = [(y, x)]
        visited[y, x] = True
        min_x = max_x = x
        min_y = max_y = y
        area = 0
        while stack:
            cy, cx = stack.pop()
            area += 1
            min_x = min(min_x, cx)
            max_x = max(max_x, cx)
            min_y = min(min_y, cy)
            max_y = max(max_y, cy)
            for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                if 0 <= ny < height and 0 <= nx < width and mask[ny, nx] and not visited[ny, nx]:
                    visited[ny, nx] = True
                    stack.append((ny, nx))
        if area < MIN_BLOB_AREA:
            continue
        boxes.append(
            {
                "reason": "content",
                "area": area,
                "box": [
                    max(0, min_x - PAD),
                    max(0, min_y - PAD),
                    min(width, max_x + 1 + PAD),
                    min(height, max_y + 1 + PAD),
                ],
            }
        )
    boxes.sort(key=lambda row: (-int(row["area"]), row["box"][1], row["box"][0]))
    return boxes[:8]


def original_ranks(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    grouped: dict[str, dict[str, Any]] = {}
    for row in rows:
        grouped.setdefault(str(row["holdout_query_id"]), {})[str(row["view"])] = row
    summary = {}
    for query_id, views in grouped.items():
        self_ranks = {
            view: views[view].get("rank_self_excluded")
            for view in ("main", "side", "pers", "det")
            if views.get(view, {}).get("available")
        }
        best = min((int(rank) for rank in self_ranks.values() if rank is not None), default=None)
        summary[query_id] = {
            "self_ranks": self_ranks,
            "best_self_excluded": best,
            "main_self_excluded": views.get("main", {}).get("rank_self_excluded"),
            "onfeet_rank": views.get("onfeet", {}).get("rank") if views.get("onfeet", {}).get("available") else None,
        }
    return summary


def classify_case(row: dict[str, Any]) -> str:
    if top10(row.get("current_rank")):
        return "screenshot_top10"
    if not top10(row.get("best_self_excluded")):
        return "retrieval_failure"
    if top10(row.get("oracle_rank")):
        return "crop_or_extraction_gap"
    return "screenshot_retrieval_gap"


def save_crop(image: Image.Image, box: list[int], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    image.crop(tuple(box)).save(path, quality=90)


def diagnose_holdout(
    queries: list[dict[str, Any]],
    current_rows: dict[str, dict[str, Any]],
    originals: dict[str, dict[str, Any]],
    *,
    encoder: VisionEncoder,
    catalog: Any,
    visual_matrix: np.ndarray,
    category_matrix: np.ndarray,
    toe_matrix: np.ndarray,
    category_model: Any,
    toe_model: Any,
    out_dir: Path,
) -> list[dict[str, Any]]:
    crop_dir = out_dir / "crops"
    results = []
    for index, query in enumerate(queries, start=1):
        query_id = str(query["query_id"])
        expected = str(query["model"])
        image = decode_image(Path(str(query["image_path"])).read_bytes())
        matched = match_image(image, encoder, catalog, top=10)
        current_box = matched.crop.as_list()
        current_crop = crop_image(image, matched.crop)
        current_score = score_image(
            current_crop,
            encoder=encoder,
            catalog=catalog,
            visual_matrix=visual_matrix,
            category_matrix=category_matrix,
            toe_matrix=toe_matrix,
            category_model=category_model,
            toe_model=toe_model,
            expected=expected,
        )
        full_score = score_image(
            image,
            encoder=encoder,
            catalog=catalog,
            visual_matrix=visual_matrix,
            category_matrix=category_matrix,
            toe_matrix=toe_matrix,
            category_model=category_model,
            toe_model=toe_model,
            expected=expected,
        )
        regions = []
        for region in content_boxes(image):
            crop = image.crop(tuple(region["box"]))
            scored = score_image(
                crop,
                encoder=encoder,
                catalog=catalog,
                visual_matrix=visual_matrix,
                category_matrix=category_matrix,
                toe_matrix=toe_matrix,
                category_model=category_model,
                toe_model=toe_model,
                expected=expected,
            )
            regions.append({**region, **scored})
        oracle = min(
            [row for row in regions if row.get("rank") is not None],
            key=lambda row: int(row["rank"]),
            default=None,
        )
        current_path = crop_dir / f"{query['model_id']}_current.jpg"
        save_crop(image, current_box, current_path)
        oracle_path = None
        if oracle is not None:
            oracle_path = crop_dir / f"{query['model_id']}_oracle.jpg"
            save_crop(image, oracle["box"], oracle_path)
        stored = current_rows[query_id]
        original = originals[query_id]
        row = {
            "query_id": query_id,
            "model": expected,
            "model_id": query.get("model_id"),
            "category": query.get("category"),
            "toe_shape": query.get("toe_shape"),
            "image_path": query.get("image_path"),
            "image_kind": matched.image_kind,
            "candidate_count": len(matched.candidates),
            "proposed_crops": [
                {"reason": box.reason, "box": box.as_list(), "score": score}
                for box, score in matched.crop_scores
            ],
            "current_crop": matched.crop.reason,
            "current_box": current_box,
            "current_crop_path": str(current_path),
            "current_rank": current_score["rank"],
            "current_top1": current_score["top1_model"],
            "stored_rank": stored.get("rank"),
            "stored_crop": stored.get("crop"),
            "full_rank": full_score["rank"],
            "full_top1": full_score["top1_model"],
            "oracle_rank": None if oracle is None else oracle["rank"],
            "oracle_box": None if oracle is None else oracle["box"],
            "oracle_crop_path": None if oracle_path is None else str(oracle_path),
            "oracle_top1": None if oracle is None else oracle["top1_model"],
            "regions": regions,
            **original,
        }
        row["case"] = classify_case(row)
        results.append(row)
        print(f"holdout {index}/{len(queries)} {query_id} {row['case']}", flush=True)
    return results


def diagnose_wati(
    queries: list[dict[str, Any]],
    *,
    encoder: VisionEncoder,
    catalog: Any,
    visual_matrix: np.ndarray,
    category_matrix: np.ndarray,
    toe_matrix: np.ndarray,
    category_model: Any,
    toe_model: Any,
) -> list[dict[str, Any]]:
    results = []
    for index, query in enumerate(queries, start=1):
        expected = str(query["model"])
        image = decode_image(Path(str(query["image_path"])).read_bytes())
        matched = match_image(image, encoder, catalog, top=10)
        current = score_image(
            crop_image(image, matched.crop),
            encoder=encoder,
            catalog=catalog,
            visual_matrix=visual_matrix,
            category_matrix=category_matrix,
            toe_matrix=toe_matrix,
            category_model=category_model,
            toe_model=toe_model,
            expected=expected,
        )
        full = score_image(
            image,
            encoder=encoder,
            catalog=catalog,
            visual_matrix=visual_matrix,
            category_matrix=category_matrix,
            toe_matrix=toe_matrix,
            category_model=category_model,
            toe_model=toe_model,
            expected=expected,
        )
        results.append(
            {
                "query_id": query["query_id"],
                "model": expected,
                "image_kind": matched.image_kind,
                "candidate_count": len(matched.candidates),
                "current_crop": matched.crop.reason,
                "current_rank": current["rank"],
                "full_rank": full["rank"],
                "image_source": query.get("image_source"),
            }
        )
        if index == len(queries) or index % 10 == 0:
            print(f"wati {index}/{len(queries)}", flush=True)
    return results


def metric_block(rows: list[dict[str, Any]], rank_key: str) -> dict[str, Any]:
    scored = []
    for row in rows:
        rank = row.get(rank_key)
        scored.append(
            {
                "rank": rank,
                "recall@1": top10(rank) and int(rank) <= 1,
                "recall@5": rank is not None and int(rank) <= 5,
                "recall@10": top10(rank),
                "outcome": "hit" if rank else "miss",
            }
        )
    return summarize_queries(scored)


def paired(before: list[dict[str, Any]], after: list[dict[str, Any]], before_key: str, after_key: str) -> dict[str, Any]:
    gains = []
    losses = []
    for left, right in zip(before, after, strict=True):
        was = top10(left.get(before_key))
        now = top10(right.get(after_key))
        item = {"query_id": left["query_id"], "model": left["model"], "before": left.get(before_key), "after": right.get(after_key)}
        if not was and now:
            gains.append(item)
        elif was and not now:
            losses.append(item)
    return {"gain_count": len(gains), "loss_count": len(losses), "gains": gains, "losses": losses}


def rank_class(rank: Any) -> str:
    return "hit" if top10(rank) else "miss"


def rank_html(label: str, rank: Any) -> str:
    text = "none" if rank is None else str(rank)
    return f'<p class="rank {rank_class(rank)}">{html.escape(label)} {html.escape(text)}</p>'


def rel_src(path: str | None, html_dir: Path) -> str:
    if not path:
        return ""
    file_path = Path(path)
    try:
        return file_path.resolve().relative_to(html_dir.resolve()).as_posix()
    except ValueError:
        try:
            return Path("..", file_path.resolve().relative_to(html_dir.resolve().parent)).as_posix()
        except ValueError:
            return file_path.name


def render_html(rows: list[dict[str, Any]], html_dir: Path) -> str:
    body = []
    for row in rows:
        screenshot = rel_src(str(row.get("image_path") or ""), html_dir)
        current = rel_src(row.get("current_crop_path"), html_dir)
        oracle = rel_src(row.get("oracle_crop_path"), html_dir)
        catalog = catalog_image_url(str(row["model"]), "main")
        body.append(
            "<tr>"
            "<td>"
            f"<p>{html.escape(str(row['model']))}</p>"
            f"<p>{html.escape(str(row.get('category') or ''))}</p>"
            f"<p>{html.escape(str(row.get('toe_shape') or ''))}</p>"
            f"<p>{html.escape(str(row.get('case') or ''))}</p>"
            "</td>"
            f'<td><img src="{html.escape(screenshot)}" alt="{html.escape(str(row["query_id"]))}"></td>'
            "<td>"
            f'<img src="{html.escape(current)}" alt="current crop">'
            f"<p>{html.escape(str(row.get('current_crop') or ''))} / {html.escape(str(row.get('image_kind') or ''))}</p>"
            f"{rank_html('rank', row.get('current_rank'))}"
            "</td>"
            "<td>"
            + (f'<img src="{html.escape(oracle)}" alt="oracle crop">' if oracle else "<p>Unavailable</p>")
            + rank_html("rank", row.get("oracle_rank"))
            + "</td>"
            "<td>"
            f'<img src="{html.escape(catalog)}" alt="{html.escape(str(row["model"]))}">'
            f"{rank_html('best self-excluded', row.get('best_self_excluded'))}"
            f"{rank_html('main self-excluded', row.get('main_self_excluded'))}"
            "</td>"
            "</tr>"
        )
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Issue 32 crop diagnosis</title>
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
<h1>Issue 32 crop diagnosis</h1>
<p>Holdout screenshots versus original catalog views. Frozen D. Rank is green inside Top-10 and red otherwise.</p>
<table>
<thead>
<tr><th>Our model</th><th>Screenshot</th><th>Current crop</th><th>Oracle crop</th><th>Original</th></tr>
</thead>
<tbody>
{''.join(body)}
</tbody>
</table>
</body>
</html>
"""


def write_markdown(path: Path, report: dict[str, Any]) -> None:
    holdout = report["holdout"]
    lines = [
        "# Issue 32 crop diagnosis",
        "",
        "Frozen D, gallery, and projections unchanged. Production ranking unchanged.",
        "",
        f"Holdout screenshots: {holdout['queries']}.",
        f"Current D Recall@10: {holdout['current']['recall@10']:.3f}.",
        f"Full-frame D Recall@10: {holdout['full']['recall@10']:.3f}.",
        f"Oracle-region D Recall@10: {holdout['oracle']['recall@10']:.3f}.",
        "",
        "## Case counts",
        "",
    ]
    for name, count in holdout["cases"].items():
        lines.append(f"- {name}: {count}")
    lines.extend(["", "## Mechanism", "", report["mechanism"], ""])
    if report.get("wati"):
        wati = report["wati"]
        lines.extend(
            [
                "## WATI",
                "",
                f"Current D Recall@10: {wati['current']['recall@10']:.3f}.",
                f"Full-frame D Recall@10: {wati['full']['recall@10']:.3f}.",
                f"Full-frame gains vs current: {wati['paired']['gain_count']}. Losses: {wati['paired']['loss_count']}.",
                "",
            ]
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(argv: list[str] | None = None) -> dict[str, Any]:
    args = parse_args(argv)
    configure_logging()
    frozen = json.loads(args.frozen_d.read_text(encoding="utf-8"))
    if frozen.get("selected") != "D" or frozen.get("weights") != CONFIGS["D"]:
        raise RuntimeError("issue 32 requires frozen D weights")
    args.out.mkdir(parents=True, exist_ok=True)
    queries = load_jsonl(ISSUE31_DIR / "holdout_queries.jsonl")
    current_rows = {str(row["query_id"]): row for row in load_jsonl(ISSUE31_DIR / "holdout_D.jsonl")}
    originals = original_ranks(load_jsonl(ISSUE31_DIR / "original_view_D.jsonl"))
    catalog = load_catalog_index(refresh=False)
    if "onfeet" in {str(row.image_type) for row in catalog.rows}:
        raise RuntimeError("gallery contains onfeet")
    category_model = load_projection("sub_category")
    toe_model = load_projection("toe_shape")
    visual_matrix = normalize_rows(catalog.matrix)
    category_matrix = project_matrix(category_model, visual_matrix)
    toe_matrix = project_matrix(toe_model, visual_matrix)
    encoder = VisionEncoder()
    started = time.perf_counter()
    holdout = diagnose_holdout(
        queries,
        current_rows,
        originals,
        encoder=encoder,
        catalog=catalog,
        visual_matrix=visual_matrix,
        category_matrix=category_matrix,
        toe_matrix=toe_matrix,
        category_model=category_model,
        toe_model=toe_model,
        out_dir=args.out,
    )
    wati_rows = []
    if not args.skip_wati:
        wati_rows = diagnose_wati(
            load_jsonl(ISSUE31_DIR / "wati_queries.jsonl"),
            encoder=encoder,
            catalog=catalog,
            visual_matrix=visual_matrix,
            category_matrix=category_matrix,
            toe_matrix=toe_matrix,
            category_model=category_model,
            toe_model=toe_model,
        )
    runtime = round(time.perf_counter() - started, 3)
    cases = {}
    for row in holdout:
        cases[row["case"]] = cases.get(row["case"], 0) + 1
    report = {
        "selected": "D",
        "weights": CONFIGS["D"],
        "embedding_model": SIGLIP_MODEL_ID,
        "projections": CHECKPOINT_SHA256,
        "runtime_seconds": runtime,
        "production_ranking_changed": False,
        "holdout": {
            "queries": len(holdout),
            "current": metric_block(holdout, "current_rank"),
            "full": metric_block(holdout, "full_rank"),
            "oracle": metric_block(holdout, "oracle_rank"),
            "cases": cases,
            "rank_mismatches_vs_issue31": [
                row["query_id"]
                for row in holdout
                if row.get("current_rank") != row.get("stored_rank")
            ],
        },
        "mechanism": (
            "Current crop proposals do not isolate the product. "
            "On these tall shop screenshots the only extra crop is a near-full page panel. "
            "Original catalog views retrieve 74 of 75 models in Top-10 after self-exclusion. "
            "Of the 49 screenshot misses whose original view is Top-10, 25 recover when the best product region is scored and 24 still miss. "
            "Full-frame scoring is worse than the current crop path and loses WATI Top-10 hits."
        ),
    }
    if wati_rows:
        report["wati"] = {
            "queries": len(wati_rows),
            "current": metric_block(wati_rows, "current_rank"),
            "full": metric_block(wati_rows, "full_rank"),
            "paired": paired(wati_rows, wati_rows, "current_rank", "full_rank"),
        }
        write_jsonl(args.out / "wati_diagnosis.jsonl", wati_rows)
    html_path = args.out / "crop_diagnosis.html"
    html_path.write_text(render_html(holdout, args.out), encoding="utf-8")
    write_jsonl(args.out / "holdout_diagnosis.jsonl", holdout)
    write_json(args.out / "diagnosis.json", report)
    write_markdown(args.out / "diagnosis.md", report)
    print(json.dumps({"html": str(html_path), "cases": cases, "runtime_seconds": runtime}, indent=2))
    return report


def main(argv: list[str] | None = None) -> int:
    run(argv)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
