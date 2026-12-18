"""Issue #3 experiment v3: validate crop/OCR before any production change.

Usage:
    python -m evaluation.experiment_v3
"""

from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import json
import logging
import subprocess
from html import escape
from io import BytesIO
from pathlib import Path
from typing import Any

import requests
from PIL import Image

from data.config import REPO_ROOT, load_dotenv
from embeddings.catalog_index import load_catalog_index
from embeddings.isolate import crop_image, pale_panels
from embeddings.match_image import match_image
from embeddings.vision_encoder import VisionEncoder
from embeddings.worker import configure_logging, decode_image
from evaluation.box_label import lookup_box_label, resolve_catalog_sku, tesseract_available
from evaluation.experiment_v2 import catalog_model_set, rank_payload, recall_block
from evaluation.hero_crop import candidate_hero_crop
from evaluation.image_match import catalog_image_url
from evaluation.retrieval_cases import load_csv_rows, normalize_model_key
from evaluation.retrieval_diagnostic import (
    DEFAULT_MATCHES,
    DEFAULT_REVIEWS,
    DEFAULT_OUT,
    DIAGNOSTIC_TOP,
    fetch_original_bytes,
    save_jpeg,
)
from evaluation.v3_ground_truth import (
    BOX_EVENTS,
    DAMAGED_EVENTS,
    LabeledExample,
    build_labeled_examples,
    catalog_punctuation_collisions,
    classify_screenshot,
    unique_image_rows,
)

logger = logging.getLogger("experiment_v3")

OUT_DIR = DEFAULT_OUT / "experiment_v3"
CRM_ROOT = Path(r"C:\Users\LENOVO\node-projects\pretty-ballerinas\pretty-crm-api")
BOX_CONTROLS = {887, 1267, 1068, 1716}
SCREENSHOT_STRATA = {"website", "social", "screenshot_other"}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Issue #3 experiment v3")
    parser.add_argument("--matches", type=Path, default=DEFAULT_MATCHES)
    parser.add_argument("--reviews", type=Path, default=DEFAULT_REVIEWS)
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    parser.add_argument("--originals", type=Path, default=DEFAULT_OUT / "images" / "originals")
    parser.add_argument("--top", type=int, default=DIAGNOSTIC_TOP)
    parser.add_argument("--skip-gpt", action="store_true")
    return parser.parse_args(argv)


def jpeg_base64(image: Image.Image) -> str:
    buffer = BytesIO()
    image.convert("RGB").save(buffer, format="JPEG", quality=85)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def load_bytes(example: LabeledExample, session: requests.Session, originals: Path) -> bytes:
    for folder in (
        originals,
        DEFAULT_OUT / "experiment_v2" / "images" / "originals",
        DEFAULT_OUT / "images" / "originals",
    ):
        cached = folder / f"{example.event_id}.jpg"
        if cached.is_file():
            return cached.read_bytes()
    raw, _url = fetch_original_bytes(example.s3_key, session)
    return raw


def _img(src: str, alt: str) -> str:
    if not src:
        return ""
    return (
        f'<img src="{escape(src, quote=True)}" alt="{escape(alt)}" width="150" height="150" '
        'style="width:150px;height:150px;object-fit:contain;background:#eee;border:1px solid #ddd"/>'
    )


def write_html(path: Path, rows: list[dict[str, Any]], metrics: dict[str, Any], recommendation: str) -> None:
    def cards(predicate) -> str:
        chunks: list[str] = []
        for row in rows:
            if not predicate(row):
                continue
            chunks.append(
                "<article style='border:1px solid #ddd;padding:10px;margin:0 0 16px 0'>"
                f"<h3>#{row['event_id']} {escape(str(row.get('stratum') or ''))} "
                f"src={escape(str(row.get('source') or ''))} "
                f"expected {escape(str(row.get('expected_raw') or '—'))}</h3>"
                "<div style='display:flex;gap:8px;flex-wrap:wrap'>"
                f"<div>{_img(row.get('original_rel') or '', 'original')}<div>original</div></div>"
                f"<div>{_img(row.get('prod_crop_rel') or '', 'prod')}<div>prod {escape(str(row.get('production_reason') or ''))}</div></div>"
                f"<div>{_img(row.get('hero_crop_rel') or '', 'hero')}<div>hero {escape(str(row.get('hero_reason') or ''))}</div></div>"
                f"<div>{_img(row.get('expected_packshot') or '', 'expected')}<div>expected</div></div>"
                f"<div>{_img(row.get('production_packshot') or '', 'prod top1')}<div>prod {escape(str(row.get('production_top1') or '—'))}</div></div>"
                f"<div>{_img(row.get('hero_packshot') or '', 'hero top1')}<div>hero {escape(str(row.get('hero_top1') or '—'))}</div></div>"
                "</div>"
                "<p>"
                f"hash={escape(str(row.get('image_sha256') or '')[:12])} "
                f"prod exact/norm={row.get('production_rank_exact')}/{row.get('production_rank_normalized')} "
                f"hero exact/norm={row.get('hero_rank_exact')}/{row.get('hero_rank_normalized')} "
                f"box_tesseract={escape(str(row.get('box_tesseract_status') or ''))} "
                f"box_gpt={escape(str(row.get('box_gpt_status') or ''))} "
                f"{escape(str(row.get('box_gpt_sku') or ''))} "
                f"eligible={row.get('metrics_eligible')}"
                "</p></article>"
            )
        return "".join(chunks)

    html = f"""<!doctype html>
<html><head><meta charset="utf-8"/><title>retrieval experiment v3</title></head>
<body style="font-family:sans-serif;max-width:1280px;margin:24px">
<h1>Issue #3 experiment v3</h1>
<p>Offline. Production crop/OCR/ranking/verifier unchanged. Vision model from CRM <code>watiImageIdentity</code>.</p>
<h2>Recommendation</h2>
<pre>{escape(recommendation)}</pre>
<h2>Metrics</h2>
<pre>{escape(json.dumps(metrics, indent=2))}</pre>
<h2>Test A — screenshots</h2>
{cards(lambda row: row.get('stratum') in SCREENSHOT_STRATA)}
<h2>Test B — box labels and controls</h2>
{cards(lambda row: row['event_id'] in BOX_EVENTS or row['event_id'] in BOX_CONTROLS)}
<h2>Test C — remaining clean photos missing Top-10</h2>
{cards(lambda row: row.get('test_c'))}
</body></html>
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(html, encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = [
        "event_id",
        "image_sha256",
        "stratum",
        "source",
        "metrics_eligible",
        "expected_raw",
        "expected_normalized",
        "production_top1",
        "production_rank_exact",
        "production_rank_normalized",
        "hero_top1",
        "hero_rank_exact",
        "hero_rank_normalized",
        "in_top10_prod_norm",
        "in_top10_hero_norm",
        "hero_reason",
        "box_tesseract_status",
        "box_gpt_status",
        "box_gpt_sku",
        "error",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in fields})


def recommend(metrics: dict[str, Any]) -> str:
    shot = metrics.get("test_a") or {}
    image_level = shot.get("unique_images") or {}
    hero = image_level.get("hero_normalized") or {}
    prod = image_level.get("production_normalized") or {}
    recovered = shot.get("recovered_top10") or []
    regressions = shot.get("regressed_top10") or []
    box = metrics.get("test_b") or {}
    gpt_correct = int(box.get("gpt_correct") or 0)
    gpt_fp = int(box.get("gpt_false_positive") or 0)
    lines = [
        f"CRM vision model inspected: {box.get('gpt_model') or 'unknown'} "
        f"(requestType={box.get('gpt_request_type') or 'watiImageIdentity'}). Not substituted.",
        f"Screenshot unique-image Recall@10 normalized: production "
        f"{(prod.get('hits@10'))}/{(prod.get('n'))} → hero {(hero.get('hits@10'))}/{(hero.get('n'))}.",
        f"Recovered Top-10: {recovered}. Regressions: {regressions}.",
        f"Box GPT correct={gpt_correct} false_positive={gpt_fp} "
        f"tesseract_available={box.get('tesseract_available')}.",
    ]
    if regressions:
        lines.append(
            "Do not deploy screenshot crop: at least one previously successful unique image regresses."
        )
        smallest = "neither"
    elif recovered and (hero.get("hits@10") or 0) > (prod.get("hits@10") or 0):
        lines.append(
            "Smallest proposed production change: screenshot hero-product crop only, gated to tall PDP/website screenshots."
        )
        smallest = "screenshot_hero_crop"
    else:
        lines.append("Do not deploy screenshot crop yet; unique-image Top-10 did not improve without caveat.")
        smallest = "neither"
    if gpt_correct and gpt_fp == 0:
        lines.append(
            "Box-label GPT extraction looks usable as a separate route, but keep it behind an explicit box/label gate after a scored Adler/Tesseract-or-GPT bakeoff."
        )
        if smallest == "neither":
            smallest = "box_label_gpt_route"
    else:
        lines.append("Do not deploy a box-label route from this run alone.")
    lines.append(f"Smallest proposed production change: {smallest}.")
    lines.append("Stop. No production behavior changes in this round.")
    return "\n".join(lines)


def run_gpt_jobs(jobs: list[dict[str, Any]], out_dir: Path) -> dict[str, Any]:
    jobs_path = out_dir / "box_gpt_jobs.json"
    out_path = out_dir / "box_gpt_results.json"
    slim = [{"eventId": job["eventId"], "jpegBase64": job["jpegBase64"]} for job in jobs]
    jobs_path.write_text(json.dumps(slim), encoding="utf-8")
    cmd = [
        "node",
        str(REPO_ROOT / "evaluation" / "crm_box_vision.js"),
        str(jobs_path),
        str(out_path),
    ]
    completed = subprocess.run(cmd, cwd=str(CRM_ROOT), check=False)
    if completed.returncode != 0 or not out_path.is_file():
        return {"model": None, "requestType": "watiImageIdentity", "rows": [], "error": completed.returncode}
    return json.loads(out_path.read_text(encoding="utf-8"))


def diagnose(
    example: LabeledExample,
    *,
    encoder: VisionEncoder,
    catalog,
    session: requests.Session,
    originals: Path,
    out_dir: Path,
    top: int,
    catalog_models: list[str],
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "event_id": example.event_id,
        "s3_key": example.s3_key,
        "source": example.source,
        "expected_raw": example.expected_raw,
        "expected_normalized": example.expected_normalized,
        "conflicting": example.conflicting,
        "metrics_eligible": example.metrics_eligible,
        "error": None,
    }
    try:
        raw = load_bytes(example, session, originals)
        digest = hashlib.sha256(raw).hexdigest()
        image = decode_image(raw)
        original_path = out_dir / "images" / "originals" / f"{example.event_id}.jpg"
        save_jpeg(image, original_path)
        production = match_image(image, encoder, catalog, top=top)
        prod_crop = crop_image(image, production.crop)
        prod_path = out_dir / "images" / "production_crops" / f"{example.event_id}.jpg"
        save_jpeg(prod_crop, prod_path)
        prod_hits = catalog.search_models(encoder.encode(prod_crop), top=top)
        prod_info = rank_payload(prod_hits, example.expected_raw)
        hero_box = candidate_hero_crop(image)
        hero_im = crop_image(image, hero_box)
        hero_path = out_dir / "images" / "hero_crops" / f"{example.event_id}.jpg"
        save_jpeg(hero_im, hero_path)
        hero_hits = catalog.search_models(encoder.encode(hero_im), top=top)
        hero_info = rank_payload(hero_hits, example.expected_raw)
        tall = image.size[1] > image.size[0] * 1.35
        stratum = classify_screenshot(
            example.event_id,
            tall=tall,
            pale_panel=bool(pale_panels(image)),
            hero_reason=hero_box.reason,
        )
        expected_pack = catalog_image_url(example.expected_raw, "main") if example.expected_raw else ""
        if hero_info.get("expected_view") and example.expected_raw:
            expected_pack = catalog_image_url(example.expected_raw, str(hero_info["expected_view"]))
        row.update(
            {
                "image_sha256": digest,
                "stratum": stratum,
                "production_reason": production.crop.reason,
                "prod_crop_rel": prod_path.relative_to(out_dir).as_posix(),
                "hero_reason": hero_box.reason,
                "hero_crop_rel": hero_path.relative_to(out_dir).as_posix(),
                "original_rel": original_path.relative_to(out_dir).as_posix(),
                "production_top1": prod_info["top1"],
                "production_rank_exact": prod_info["expected_rank_exact"],
                "production_rank_normalized": prod_info["expected_rank_normalized"],
                "production_packshot": prod_info["top1_packshot"],
                "hero_top1": hero_info["top1"],
                "hero_rank_exact": hero_info["expected_rank_exact"],
                "hero_rank_normalized": hero_info["expected_rank_normalized"],
                "hero_packshot": hero_info["top1_packshot"],
                "in_top10_prod_norm": prod_info["in_top10_normalized"],
                "in_top10_hero_norm": hero_info["in_top10_normalized"],
                "expected_packshot": expected_pack,
                "jpeg_base64": jpeg_base64(image) if example.event_id in BOX_EVENTS or example.event_id in BOX_CONTROLS else None,
            }
        )
        if example.event_id in BOX_EVENTS or example.event_id in BOX_CONTROLS:
            tess = lookup_box_label(image, catalog_models)
            row["box_tesseract_status"] = tess.get("status")
            row["box_tesseract"] = tess
    except Exception as exc:
        logger.exception("event %s failed", example.event_id)
        row["error"] = str(exc)
        row["stratum"] = "error"
    return row


def summarize(
    rows: list[dict[str, Any]],
    collisions: dict[str, list[str]],
    gpt: dict[str, Any],
    catalog_models: list[str],
) -> dict[str, Any]:
    eligible = [row for row in rows if row.get("metrics_eligible") and not row.get("error")]
    unique_eligible, hash_meta = unique_image_rows(eligible)
    screenshots = [row for row in eligible if row.get("stratum") in SCREENSHOT_STRATA]
    unique_shots, shot_hash = unique_image_rows(screenshots)
    recovered = [
        row["event_id"]
        for row in unique_shots
        if row.get("in_top10_hero_norm") and not row.get("in_top10_prod_norm")
    ]
    regressed = [
        row["event_id"]
        for row in unique_shots
        if row.get("in_top10_prod_norm") and not row.get("in_top10_hero_norm")
    ]
    by_stratum: dict[str, Any] = {}
    for name in ("website", "social", "screenshot_other"):
        subset = [row for row in unique_shots if row.get("stratum") == name]
        by_stratum[name] = {
            "n_unique": len(subset),
            "production": recall_block(subset, "production_rank_normalized"),
            "hero": recall_block(subset, "hero_rank_normalized"),
        }
    gpt_rows = {int(item["eventId"]): item for item in gpt.get("rows") or []}
    box_eval = []
    gpt_correct = gpt_fp = gpt_abstain = 0
    for row in rows:
        gpt_item = gpt_rows.get(int(row["event_id"]))
        if not gpt_item:
            continue
        tokens = list(gpt_item.get("candidate_model_ids") or [])
        printed = str(gpt_item.get("printed_text") or "").strip()
        if printed:
            tokens = list(dict.fromkeys([*tokens, printed]))
        resolved = resolve_catalog_sku(tokens, catalog_models)
        expected = row.get("expected_normalized")
        status = resolved.get("status")
        sku_norm = normalize_model_key(resolved.get("sku")) if resolved.get("sku") else None
        row["box_gpt_status"] = status
        row["box_gpt_sku"] = resolved.get("sku")
        row["box_gpt"] = {**gpt_item, "resolved": resolved}
        is_box = row["event_id"] in BOX_EVENTS
        is_control = row["event_id"] in BOX_CONTROLS
        if is_box and row.get("metrics_eligible"):
            if status == "match" and sku_norm == expected:
                gpt_correct += 1
            elif status == "match":
                gpt_fp += 1
            else:
                gpt_abstain += 1
        if is_control and status == "match":
            gpt_fp += 1
        box_eval.append(
            {
                "event_id": row["event_id"],
                "control": is_control,
                "status": status,
                "sku": resolved.get("sku"),
                "tokens": tokens,
                "elapsedMs": gpt_item.get("elapsedMs"),
                "error": gpt_item.get("error"),
            }
        )
    test_c = [
        row
        for row in unique_eligible
        if row.get("stratum") == "photo"
        and not row.get("in_top10_prod_norm")
        and row["event_id"] not in DAMAGED_EVENTS
        and row["event_id"] not in BOX_EVENTS
    ]
    for row in rows:
        row["test_c"] = any(item["event_id"] == row["event_id"] for item in test_c)
    return {
        "dataset": {
            "events": len(rows),
            "eligible_events": len(eligible),
            "unique_eligible_images": hash_meta,
            "punctuation_collision_groups": len(collisions),
            "collision_examples": {key: values for key, values in list(collisions.items())[:12]},
            "rule": ". and _ are the same model; raw IDs retained",
        },
        "test_a": {
            "eligible_screenshot_events": len(screenshots),
            "unique_image_meta": shot_hash,
            "event_level": {
                "production_normalized": recall_block(screenshots, "production_rank_normalized"),
                "hero_normalized": recall_block(screenshots, "hero_rank_normalized"),
            },
            "unique_images": {
                "production_normalized": recall_block(unique_shots, "production_rank_normalized"),
                "hero_normalized": recall_block(unique_shots, "hero_rank_normalized"),
            },
            "by_stratum_unique": by_stratum,
            "recovered_top10": recovered,
            "regressed_top10": regressed,
        },
        "test_b": {
            "tesseract_available": tesseract_available(),
            "gpt_model": gpt.get("model"),
            "gpt_request_type": gpt.get("requestType"),
            "gpt_correct": gpt_correct,
            "gpt_false_positive": gpt_fp,
            "gpt_abstain": gpt_abstain,
            "events": box_eval,
        },
        "test_c": {
            "n": len(test_c),
            "events": [
                {
                    "event_id": row["event_id"],
                    "expected": row.get("expected_raw"),
                    "prod_top1": row.get("production_top1"),
                    "prod_rank_normalized": row.get("production_rank_normalized"),
                    "hero_rank_normalized": row.get("hero_rank_normalized"),
                }
                for row in test_c
            ],
        },
        "event_1267": next(
            (
                {
                    "exact": row.get("production_rank_exact"),
                    "normalized": row.get("production_rank_normalized"),
                    "top1": row.get("production_top1"),
                }
                for row in rows
                if row["event_id"] == 1267
            ),
            None,
        ),
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    matches = load_csv_rows(args.matches)
    reviews = load_csv_rows(args.reviews)
    examples = build_labeled_examples(matches, reviews)
    out_dir: Path = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    catalog = load_catalog_index()
    encoder = VisionEncoder()
    models = catalog_model_set(catalog)
    collisions = catalog_punctuation_collisions(models)
    rows: list[dict[str, Any]] = []
    with requests.Session() as session:
        for example in examples:
            logger.info("v3 event %s", example.event_id)
            row = diagnose(
                example,
                encoder=encoder,
                catalog=catalog,
                session=session,
                originals=args.originals,
                out_dir=out_dir,
                top=int(args.top),
                catalog_models=models,
            )
            row["catalog_models_ref"] = models
            rows.append(row)
    gpt: dict[str, Any] = {"model": None, "requestType": "watiImageIdentity", "rows": []}
    if not args.skip_gpt:
        jobs = [
            {"eventId": row["event_id"], "jpegBase64": row["jpeg_base64"]}
            for row in rows
            if row.get("jpeg_base64")
        ]
        if jobs:
            gpt = run_gpt_jobs(jobs, out_dir)
    metrics = summarize(rows, collisions, gpt, models)
    for row in rows:
        row.pop("jpeg_base64", None)
        row.pop("catalog_models_ref", None)
    recommendation = recommend(metrics)
    write_csv(out_dir / "per_image.csv", rows)
    write_html(out_dir / "experiment_v3.html", rows, metrics, recommendation)
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (out_dir / "recommendation.md").write_text(recommendation + "\n", encoding="utf-8")
    (out_dir / "experiment_v3.json").write_text(
        json.dumps({"metrics": metrics, "recommendation": recommendation, "rows": rows}, indent=2, default=str),
        encoding="utf-8",
    )
    return {"metrics": metrics, "recommendation": recommendation}


def main(argv: list[str] | None = None) -> int:
    configure_logging()
    load_dotenv(REPO_ROOT / ".env")
    args = parse_args(argv)
    result = run(args)
    print(json.dumps({"metrics": result["metrics"], "recommendation": result["recommendation"]}, indent=2))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
