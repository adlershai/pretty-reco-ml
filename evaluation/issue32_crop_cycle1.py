"""Issue 32 cycle 1: hero crop, or first product tile when the hero is lifestyle.

Usage:
    python -m evaluation.issue32_crop_cycle1

Keeps frozen D, the gallery, and projection artifacts unchanged.
Does not change production ranking or match_image preprocessing.
"""

from __future__ import annotations

import argparse
import html
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from data.config import LOCAL_ROOT
from embeddings.catalog_index import load_catalog_index
from embeddings.isolate import crop_image
from embeddings.match_image import match_image
from embeddings.vision_encoder import SIGLIP_MODEL_ID, VisionEncoder
from embeddings.worker import configure_logging, decode_image
from evaluation.combined_similarity import CONFIGS, normalize_rows, project_matrix
from evaluation.image_match import catalog_image_url
from evaluation.issue28_cycle1 import CHECKPOINT_SHA256, load_projection, write_json, write_jsonl
from evaluation.issue32_crop_diagnosis import metric_block, paired, score_image, top10
from evaluation.negative_review import load_jsonl

OUT_DIR = LOCAL_ROOT / "outputs" / "recognition_eval" / "issue32" / "cycle1"
ISSUE31_DIR = LOCAL_ROOT / "outputs" / "recognition_eval" / "issue31"
ISSUE32_DIR = LOCAL_ROOT / "outputs" / "recognition_eval" / "issue32"
FROZEN_D_PATH = LOCAL_ROOT / "outputs" / "recognition_eval" / "issue28_cycle1" / "frozen_d.json"
SCREENSHOT_SIZE = (780, 1688)
HERO_BOX = (62, 200, 719, 856)
TILES = (
    ("tl", (75, 890, 376, 1190)),
    ("tr", (400, 890, 704, 1190)),
    ("bl", (75, 1238, 376, 1440)),
    ("br", (400, 1238, 704, 1440)),
)
HERO_CORNER = 80
TILE_CORNER = 40
LIFESTYLE_CORNER_STD = 4.0
TILE_PRESENT_FRAC = 0.2


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Issue 32 cycle 1 hero or first product tile")
    parser.add_argument("--frozen-d", type=Path, default=FROZEN_D_PATH)
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    parser.add_argument("--skip-wati", action="store_true")
    return parser.parse_args(argv)


def luma_sat(image: Image.Image) -> tuple[np.ndarray, np.ndarray]:
    array = np.asarray(image.convert("RGB"), dtype=np.float32)
    luma = 0.299 * array[:, :, 0] + 0.587 * array[:, :, 1] + 0.114 * array[:, :, 2]
    sat = array.max(axis=2) - array.min(axis=2)
    return luma, sat


def corner_std(luma: np.ndarray, corner: int) -> float:
    height, width = luma.shape
    size = min(corner, height, width)
    patches = (
        luma[:size, :size],
        luma[:size, -size:],
        luma[-size:, :size],
        luma[-size:, -size:],
    )
    return float(np.concatenate([patch.ravel() for patch in patches]).std())


def tile_present(image: Image.Image) -> bool:
    luma, _sat = luma_sat(image)
    return float((luma < 254).mean()) >= TILE_PRESENT_FRAC


def is_lifestyle(image: Image.Image, corner: int) -> tuple[bool, float]:
    luma, _sat = luma_sat(image)
    std = corner_std(luma, corner)
    return std > LIFESTYLE_CORNER_STD, std


def select_crop(image: Image.Image) -> dict[str, Any]:
    if image.size != SCREENSHOT_SIZE:
        return {
            "layout_ok": False,
            "hero_lifestyle": None,
            "hero_corner_std": None,
            "selected": None,
            "selected_box": None,
            "no_suitable_tile": False,
            "tiles": [],
        }
    hero = image.crop(HERO_BOX)
    hero_lifestyle, hero_std = is_lifestyle(hero, HERO_CORNER)
    tiles = []
    selected = "hero"
    selected_box = list(HERO_BOX)
    no_suitable_tile = False
    if hero_lifestyle:
        selected = None
        selected_box = None
        for name, box in TILES:
            tile = image.crop(box)
            present = tile_present(tile)
            lifestyle, std = is_lifestyle(tile, TILE_CORNER) if present else (False, 0.0)
            tiles.append(
                {
                    "tile": name,
                    "box": list(box),
                    "present": present,
                    "lifestyle": lifestyle,
                    "corner_std": std,
                }
            )
            if selected is None and present and not lifestyle:
                selected = name
                selected_box = list(box)
        no_suitable_tile = selected is None
    return {
        "layout_ok": True,
        "hero_lifestyle": hero_lifestyle,
        "hero_corner_std": hero_std,
        "selected": selected,
        "selected_box": selected_box,
        "no_suitable_tile": no_suitable_tile,
        "tiles": tiles,
    }


def rel_src(path: str | None, html_dir: Path) -> str:
    if not path:
        return ""
    file_path = Path(path).resolve()
    try:
        return Path(os.path.relpath(file_path, html_dir.resolve())).as_posix()
    except ValueError:
        return file_path.name


def rank_html(label: str, rank: Any) -> str:
    text = "none" if rank is None else str(rank)
    css = "hit" if top10(rank) else "miss"
    return f'<p class="rank {css}">{html.escape(label)} {html.escape(text)}</p>'


def render_html(rows: list[dict[str, Any]], html_dir: Path) -> str:
    body = []
    for row in rows:
        screenshot = rel_src(str(row.get("image_path") or ""), html_dir)
        selected = rel_src(row.get("selected_crop_path"), html_dir)
        current = rel_src(row.get("current_crop_path"), html_dir)
        catalog = catalog_image_url(str(row["model"]), "main")
        body.append(
            "<tr>"
            "<td>"
            f"<p>{html.escape(str(row['model']))}</p>"
            f"<p>{html.escape(str(row.get('category') or ''))}</p>"
            f"<p>{html.escape(str(row.get('selected') or 'none'))}</p>"
            f"<p>{'lifestyle hero' if row.get('hero_lifestyle') else 'product hero'}</p>"
            "</td>"
            f'<td><img src="{html.escape(screenshot)}" alt="{html.escape(str(row["query_id"]))}"></td>'
            "<td>"
            f'<img src="{html.escape(current)}" alt="current crop">'
            f"{rank_html('rank', row.get('current_rank'))}"
            "</td>"
            "<td>"
            + (f'<img src="{html.escape(selected)}" alt="selected crop">' if selected else "<p>No suitable tile</p>")
            + rank_html("rank", row.get("revised_rank"))
            + "</td>"
            f'<td><img src="{html.escape(catalog)}" alt="{html.escape(str(row["model"]))}"></td>'
            "</tr>"
        )
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Issue 32 cycle 1 crop</title>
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
<h1>Issue 32 cycle 1 crop</h1>
<p>Product hero uses the hero. Lifestyle hero uses the first non-lifestyle product tile. Frozen D. Rank is green inside Top-10 and red otherwise.</p>
<table>
<thead>
<tr><th>Our model</th><th>Screenshot</th><th>Current crop</th><th>Selected crop</th><th>Original</th></tr>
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
    current = holdout["current"]
    revised = holdout["revised"]
    paired_rows = holdout["paired"]
    lines = [
        "# Issue 32 cycle 1 crop",
        "",
        "Frozen D, gallery, and projections unchanged. Production ranking unchanged.",
        "Product hero uses the hero. Lifestyle hero uses the first non-lifestyle product tile.",
        "Only the selected image is scored. WATI keeps the existing crop path.",
        "",
        f"Holdout screenshots: {holdout['queries']}.",
        f"Current D Recall@1/5/10: {current['recall@1']:.3f} / {current['recall@5']:.3f} / {current['recall@10']:.3f}.",
        f"Revised D Recall@1/5/10: {revised['recall@1']:.3f} / {revised['recall@5']:.3f} / {revised['recall@10']:.3f}.",
        f"Paired Top-10 gains: {paired_rows['gain_count']}. Losses: {paired_rows['loss_count']}.",
        f"Lifestyle heroes: {holdout['lifestyle_heroes']}. Product heroes: {holdout['product_heroes']}.",
        f"No suitable tile: {holdout['no_suitable_tile']}.",
        "",
        "## Gains",
        "",
    ]
    if paired_rows["gains"]:
        for row in paired_rows["gains"]:
            lines.append(f"- {row['model']}: {row['before']} -> {row['after']}")
    else:
        lines.append("- none")
    lines.extend(["", "## Losses", ""])
    if paired_rows["losses"]:
        for row in paired_rows["losses"]:
            lines.append(f"- {row['model']}: {row['before']} -> {row['after']}")
    else:
        lines.append("- none")
    if holdout["no_suitable_tile_cases"]:
        lines.extend(["", "## No suitable tile", ""])
        for row in holdout["no_suitable_tile_cases"]:
            lines.append(f"- {row['model']}")
    if report.get("wati"):
        wati = report["wati"]
        lines.extend(
            [
                "",
                "## WATI",
                "",
                "Existing match_image preprocessing.",
                f"Current D Recall@10: {wati['current']['recall@10']:.3f}.",
                f"Rank mismatches vs issue 31: {wati['rank_mismatches']}.",
                "",
            ]
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(argv: list[str] | None = None) -> dict[str, Any]:
    args = parse_args(argv)
    configure_logging()
    frozen = json.loads(args.frozen_d.read_text(encoding="utf-8"))
    if frozen.get("selected") != "D" or frozen.get("weights") != CONFIGS["D"]:
        raise RuntimeError("issue 32 cycle 1 requires frozen D weights")
    args.out.mkdir(parents=True, exist_ok=True)
    crop_dir = args.out / "crops"
    crop_dir.mkdir(parents=True, exist_ok=True)

    queries = load_jsonl(ISSUE31_DIR / "holdout_queries.jsonl")
    stored_current = {
        str(row["query_id"]): row for row in load_jsonl(ISSUE32_DIR / "holdout_diagnosis.jsonl")
    }
    stored_issue31 = {str(row["query_id"]): row for row in load_jsonl(ISSUE31_DIR / "holdout_D.jsonl")}
    catalog = load_catalog_index(refresh=False)
    if "onfeet" in {str(row.image_type) for row in catalog.rows}:
        raise RuntimeError("gallery contains onfeet")
    if catalog.image_count != 7899 or catalog.model_count != 2728:
        raise RuntimeError("gallery coverage changed")
    category_model = load_projection("sub_category")
    toe_model = load_projection("toe_shape")
    visual_matrix = normalize_rows(catalog.matrix)
    category_matrix = project_matrix(category_model, visual_matrix)
    toe_matrix = project_matrix(toe_model, visual_matrix)
    encoder = VisionEncoder()
    started = time.perf_counter()

    holdout = []
    for index, query in enumerate(queries, start=1):
        query_id = str(query["query_id"])
        expected = str(query["model"])
        image = decode_image(Path(str(query["image_path"])).read_bytes())
        matched = match_image(image, encoder, catalog, top=10)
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
        selection = select_crop(image)
        current_path = crop_dir / f"{query['model_id']}_current.jpg"
        current_crop.save(current_path, quality=90)
        selected_path = None
        revised_score = {"rank": None, "top1_model": None, "top1_view": None}
        if selection["selected_box"] is not None:
            selected_crop = image.crop(tuple(selection["selected_box"]))
            selected_path = crop_dir / f"{query['model_id']}_selected.jpg"
            selected_crop.save(selected_path, quality=90)
            revised_score = score_image(
                selected_crop,
                encoder=encoder,
                catalog=catalog,
                visual_matrix=visual_matrix,
                category_matrix=category_matrix,
                toe_matrix=toe_matrix,
                category_model=category_model,
                toe_model=toe_model,
                expected=expected,
            )
        stored = stored_current[query_id]
        issue31 = stored_issue31[query_id]
        row = {
            "query_id": query_id,
            "model": expected,
            "model_id": query.get("model_id"),
            "category": query.get("category"),
            "toe_shape": query.get("toe_shape"),
            "image_path": query.get("image_path"),
            "image_size": list(image.size),
            "current_crop": matched.crop.reason,
            "current_box": matched.crop.as_list(),
            "current_crop_path": str(current_path),
            "current_rank": current_score["rank"],
            "current_top1": current_score["top1_model"],
            "stored_issue32_rank": stored.get("current_rank"),
            "stored_issue31_rank": issue31.get("rank"),
            "revised_rank": revised_score["rank"],
            "revised_top1": revised_score["top1_model"],
            "selected_crop_path": None if selected_path is None else str(selected_path),
            **selection,
        }
        holdout.append(row)
        print(
            f"holdout {index}/{len(queries)} {query_id} {row['selected']} "
            f"{row['current_rank']}->{row['revised_rank']}",
            flush=True,
        )

    wati_rows = []
    if not args.skip_wati:
        stored_wati = {str(row["query_id"]): row for row in load_jsonl(ISSUE31_DIR / "wati_D.jsonl")}
        stored_wati32 = {
            str(row["query_id"]): row for row in load_jsonl(ISSUE32_DIR / "wati_diagnosis.jsonl")
        }
        for index, query in enumerate(load_jsonl(ISSUE31_DIR / "wati_queries.jsonl"), start=1):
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
            query_id = str(query["query_id"])
            wati_rows.append(
                {
                    "query_id": query_id,
                    "model": expected,
                    "image_kind": matched.image_kind,
                    "current_crop": matched.crop.reason,
                    "current_rank": current["rank"],
                    "stored_issue31_rank": stored_wati[query_id].get("rank"),
                    "stored_issue32_rank": stored_wati32[query_id].get("current_rank"),
                    "preprocessing": "match_image",
                }
            )
            if index % 10 == 0 or index == len(stored_wati):
                print(f"wati {index}/{len(stored_wati)}", flush=True)

    runtime = round(time.perf_counter() - started, 3)
    paired_rows = paired(holdout, holdout, "current_rank", "revised_rank")
    no_tile = [
        {"query_id": row["query_id"], "model": row["model"]}
        for row in holdout
        if row.get("no_suitable_tile")
    ]
    report = {
        "selected": "D",
        "weights": CONFIGS["D"],
        "embedding_model": SIGLIP_MODEL_ID,
        "projections": CHECKPOINT_SHA256,
        "runtime_seconds": runtime,
        "production_ranking_changed": False,
        "rule": {
            "product_hero": "hero",
            "lifestyle_hero": "first non-lifestyle product tile",
            "lifestyle_check": "corner_std > 4",
            "score": "selected image only",
        },
        "gallery": {
            "images": catalog.image_count,
            "models": catalog.model_count,
            "onfeet_indexed": False,
        },
        "holdout": {
            "queries": len(holdout),
            "current": metric_block(holdout, "current_rank"),
            "revised": metric_block(holdout, "revised_rank"),
            "paired": paired_rows,
            "lifestyle_heroes": sum(1 for row in holdout if row.get("hero_lifestyle")),
            "product_heroes": sum(1 for row in holdout if row.get("hero_lifestyle") is False),
            "no_suitable_tile": len(no_tile),
            "no_suitable_tile_cases": no_tile,
            "layout_failures": [row["query_id"] for row in holdout if not row.get("layout_ok")],
            "rank_mismatches_vs_issue32": [
                row["query_id"]
                for row in holdout
                if row.get("current_rank") != row.get("stored_issue32_rank")
            ],
            "rank_mismatches_vs_issue31": [
                row["query_id"]
                for row in holdout
                if row.get("current_rank") != row.get("stored_issue31_rank")
            ],
        },
    }
    if wati_rows:
        report["wati"] = {
            "queries": len(wati_rows),
            "preprocessing": "match_image",
            "current": metric_block(wati_rows, "current_rank"),
            "rank_mismatches": [
                row["query_id"]
                for row in wati_rows
                if row.get("current_rank") != row.get("stored_issue31_rank")
                or row.get("current_rank") != row.get("stored_issue32_rank")
            ],
        }
        write_jsonl(args.out / "wati_cycle1.jsonl", wati_rows)
    html_path = args.out / "cycle1.html"
    html_path.write_text(render_html(holdout, args.out), encoding="utf-8")
    write_jsonl(args.out / "holdout_cycle1.jsonl", holdout)
    write_json(args.out / "cycle1.json", report)
    write_markdown(args.out / "cycle1.md", report)
    print(
        json.dumps(
            {
                "html": str(html_path),
                "revised_recall@10": report["holdout"]["revised"]["recall@10"],
                "gains": paired_rows["gain_count"],
                "losses": paired_rows["loss_count"],
                "runtime_seconds": runtime,
            },
            indent=2,
        )
    )
    return report


def main(argv: list[str] | None = None) -> int:
    run(argv)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
