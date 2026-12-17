"""Offline A/B follow-up to the retrieval diagnostic (issue #3).

Does not change production matching, Top-10, or the verifier.

Usage:
    python -m evaluation.experiment_v2
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
from html import escape
from pathlib import Path
from typing import Any

import requests
from PIL import Image

from data.config import LOCAL_ROOT, REPO_ROOT, load_dotenv
from embeddings.catalog_index import CatalogIndex, load_catalog_index
from embeddings.isolate import crop_image
from embeddings.match_image import match_image
from embeddings.vision_encoder import VisionEncoder
from embeddings.worker import configure_logging, decode_image
from evaluation.box_label import lookup_box_label, tesseract_available
from evaluation.hero_crop import candidate_hero_crop
from evaluation.image_match import catalog_image_url
from evaluation.retrieval_cases import (
    failed_cases,
    join_review_cases,
    load_csv_rows,
    normalize_model_key,
)
from evaluation.retrieval_diagnostic import (
    DEFAULT_MATCHES,
    DEFAULT_REVIEWS,
    DEFAULT_OUT,
    DIAGNOSTIC_TOP,
    HISTORICAL_TOP,
    K_VALUES,
    catalog_has_model,
    fetch_original_bytes,
    hit_payload,
    model_rank,
    model_rank_normalized,
    save_jpeg,
)

logger = logging.getLogger("experiment_v2")

OUT_DIR = DEFAULT_OUT / "experiment_v2"
SCREENSHOTS = {967, 1041, 1068, 1070, 1071, 1072, 1379, 1666, 1731, 1734, 1735, 1737}
BOX_LABELS = {1746, 1747, 1773}
CLEAN_SHOES = {1267, 1379, 1716}
DAMAGED = {1771, 1772}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Issue #3 experiment_v2 isolation/OCR/ranking A/B")
    parser.add_argument("--matches", type=Path, default=DEFAULT_MATCHES)
    parser.add_argument("--reviews", type=Path, default=DEFAULT_REVIEWS)
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    parser.add_argument("--originals", type=Path, default=DEFAULT_OUT / "images" / "originals")
    parser.add_argument("--top", type=int, default=DIAGNOSTIC_TOP)
    return parser.parse_args(argv)


def cohort_for(event_id: int) -> str:
    tags: list[str] = []
    if event_id in SCREENSHOTS:
        tags.append("screenshot")
    if event_id in BOX_LABELS:
        tags.append("box_label")
    if event_id in CLEAN_SHOES:
        tags.append("clean_shoe")
    if event_id in DAMAGED:
        tags.append("damaged_closeup")
    return ",".join(tags) or "other"


def rank_payload(hits: list[Any], expected: str | None) -> dict[str, Any]:
    exact_rank, exact_hit = model_rank(hits, expected)
    norm_rank, norm_hit = model_rank_normalized(hits, expected)
    top1 = hits[0] if hits else None
    return {
        "top1": top1.model if top1 else None,
        "top1_score": float(top1.model_score) if top1 else None,
        "top1_view": top1.best_image_type if top1 else None,
        "top1_packshot": catalog_image_url(top1.model, top1.best_image_type or "main") if top1 else "",
        "expected_rank_exact": exact_rank,
        "expected_rank_normalized": norm_rank,
        "expected_view": exact_hit.best_image_type if exact_hit else None,
        "expected_score": float(exact_hit.model_score) if exact_hit else None,
        "normalized_model": getattr(norm_hit, "model", None) if norm_hit else None,
        "in_top10_exact": exact_rank is not None and exact_rank <= HISTORICAL_TOP,
        "in_top10_normalized": norm_rank is not None and norm_rank <= HISTORICAL_TOP,
        "candidates": [hit_payload(hit) for hit in hits[:8]],
    }


def recall_block(rows: list[dict[str, Any]], rank_key: str) -> dict[str, Any]:
    n = len(rows)
    block: dict[str, Any] = {"n": n, "denominator_note": "confirmed SKU, conflicting labels excluded"}
    for k in K_VALUES:
        hits = sum(
            1
            for row in rows
            if row.get(rank_key) is not None and int(row[rank_key]) <= k
        )
        block[f"recall@{k}"] = round(hits / n, 4) if n else None
        block[f"hits@{k}"] = hits
    return block


def load_original(case, session: requests.Session, originals: Path) -> Image.Image:
    cached = originals / f"{case.event_id}.jpg"
    if cached.is_file():
        return decode_image(cached.read_bytes())
    raw, _url = fetch_original_bytes(case.s3_key, session)
    return decode_image(raw)


def catalog_model_set(catalog: CatalogIndex) -> list[str]:
    return sorted({row.model for row in catalog.rows})


def expected_view_urls(catalog: CatalogIndex, model: str | None) -> list[dict[str, str]]:
    if not model:
        return []
    views: list[str] = []
    for row in catalog.rows:
        if row.model == model and row.image_type not in views:
            views.append(row.image_type)
    return [
        {"view": view, "url": catalog_image_url(model, view), "model": model}
        for view in views
    ]


def recommend(metrics: dict[str, Any]) -> str:
    shot = metrics.get("screenshot") or {}
    prod10 = (shot.get("production_exact") or {}).get("hits@10")
    hero10 = (shot.get("hero_exact") or {}).get("hits@10")
    n_shot = (shot.get("production_exact") or {}).get("n") or 0
    regressions = int(shot.get("regressions_top10_exact") or 0)
    recovered = int(shot.get("recovered_top10_exact") or 0)
    box = metrics.get("box_label") or {}
    box_correct = int(box.get("correct_unambiguous") or 0)
    box_n = int(box.get("n") or 0)
    ocr_ok = bool((metrics.get("box_label") or {}).get("tesseract_available"))
    ocr_caveat = (
        ""
        if ocr_ok
        else " Box-label OCR was not scored: Tesseract is not installed on this machine; "
        "production already uses Tesseract, so do not add a new OCR engine."
    )
    if recovered > 0 and regressions == 0 and (hero10 or 0) > (prod10 or 0):
        return (
            f"Implement next: candidate hero-product crop for screenshots only "
            f"(recovered {recovered} Top-10 exact, regressions {regressions}, "
            f"screenshot Recall@10 {prod10}/{n_shot} → {hero10}/{n_shot}). "
            "Keep MATCH_VERIFY_TOP=10 and do not change SigLIP."
            f"{ocr_caveat}"
        )
    if box_correct and box_correct == box_n:
        return (
            f"Implement next: box-label OCR routing with existing Tesseract "
            f"({box_correct}/{box_n} unambiguous catalog matches). "
            "Do not use visual similarity as the primary method on those images."
        )
    if box_correct > 0:
        return (
            f"Implement next: box-label OCR routing for images with a printed SKU "
            f"({box_correct}/{box_n} unambiguous). Screenshot hero crop recovered "
            f"{recovered} and regressed {regressions} Top-10 exact. "
            "Keep visual retrieval unchanged until the crop ablation is cleaner."
        )
    if recovered > regressions:
        return (
            f"Implement next: hero-product crop, gated to screenshot/PDP images "
            f"(recovered {recovered}, regressions {regressions}). Re-run the full "
            "confirmed set before any production switch."
        )
    return (
        "Do not change production yet. Neither the hero crop nor box OCR is a clean "
        "single win: inspect experiment_v2.html and keep MATCH_VERIFY_TOP=10."
    )


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = [
        "event_id",
        "cohort",
        "metrics_eligible",
        "expected_model",
        "expected_normalized",
        "conflicting_history",
        "production_top1",
        "production_rank_exact",
        "production_rank_normalized",
        "hero_top1",
        "hero_rank_exact",
        "hero_rank_normalized",
        "hero_reason",
        "box_status",
        "box_sku",
        "box_tokens",
        "in_top10_prod_exact",
        "in_top10_hero_exact",
        "error",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in fields})


def _img(src: str, alt: str) -> str:
    if not src:
        return ""
    return (
        f'<img src="{escape(src, quote=True)}" alt="{escape(alt)}" width="160" height="160" '
        'style="width:160px;height:160px;object-fit:contain;background:#eee;border:1px solid #ddd"/>'
    )


def write_html(
    path: Path,
    rows: list[dict[str, Any]],
    metrics: dict[str, Any],
    recommendation: str,
) -> None:
    def card(row: dict[str, Any]) -> str:
        return (
            "<article style='border:1px solid #ddd;padding:12px;margin:0 0 18px 0'>"
            f"<h3>#{row['event_id']} · {escape(str(row.get('cohort') or ''))} · "
            f"expected {escape(str(row.get('expected_model') or '—'))}</h3>"
            "<div style='display:flex;gap:10px;flex-wrap:wrap'>"
            f"<div>{_img(row.get('original_rel') or '', 'original')}<div>original</div></div>"
            f"<div>{_img(row.get('prod_crop_rel') or '', 'production crop')}<div>production {escape(str(row.get('production_reason') or ''))}</div></div>"
            f"<div>{_img(row.get('hero_crop_rel') or '', 'hero crop')}<div>hero {escape(str(row.get('hero_reason') or ''))}</div></div>"
            f"<div>{_img(row.get('expected_packshot') or '', 'expected')}<div>expected</div></div>"
            f"<div>{_img(row.get('production_packshot') or '', 'prod top1')}<div>prod top1 {escape(str(row.get('production_top1') or '—'))}</div></div>"
            f"<div>{_img(row.get('hero_packshot') or '', 'hero top1')}<div>hero top1 {escape(str(row.get('hero_top1') or '—'))}</div></div>"
            "</div>"
            "<p>"
            f"prod exact/norm rank={row.get('production_rank_exact')}/{row.get('production_rank_normalized')} "
            f"hero exact/norm rank={row.get('hero_rank_exact')}/{row.get('hero_rank_normalized')} "
            f"box={escape(str(row.get('box_status') or ''))} {escape(str(row.get('box_sku') or ''))} "
            f"tokens={escape(str(row.get('box_tokens') or ''))} "
            f"eligible={row.get('metrics_eligible')} conflict={row.get('conflicting_history')}"
            "</p>"
            f"<p>{escape(str(row.get('notes') or ''))}</p>"
            "</article>"
        )

    screenshot_cards = "".join(card(row) for row in rows if row["event_id"] in SCREENSHOTS)
    box_cards = "".join(card(row) for row in rows if row["event_id"] in BOX_LABELS)
    rank_cards = "".join(
        card(row) for row in rows if row["event_id"] in CLEAN_SHOES or row["event_id"] in DAMAGED
    )
    html = f"""<!doctype html>
<html><head><meta charset="utf-8"/><title>retrieval experiment v2</title></head>
<body style="font-family:sans-serif;max-width:1280px;margin:24px">
<h1>Issue #3 experiment v2</h1>
<p>Offline A/B. Production matcher, Top-10 and verifier were not changed. OCR uses existing Tesseract.</p>
<h2>Recommendation</h2>
<p><b>{escape(recommendation)}</b></p>
<pre>{escape(json.dumps(metrics, indent=2))}</pre>
<h2>Screenshot crop A/B</h2>
{screenshot_cards}
<h2>Box-label OCR routing</h2>
{box_cards}
<h2>Clean / damaged ranking inspection</h2>
{rank_cards}
</body></html>
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(html, encoding="utf-8")


def diagnose_case(
    case,
    *,
    encoder: VisionEncoder,
    catalog: CatalogIndex,
    session: requests.Session,
    originals: Path,
    out_dir: Path,
    top: int,
    catalog_models: list[str],
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "event_id": case.event_id,
        "s3_key": case.s3_key,
        "cohort": cohort_for(case.event_id),
        "expected_model": case.expected_model,
        "expected_normalized": normalize_model_key(case.expected_model) or None,
        "conflicting_history": case.conflicting_history,
        "metrics_eligible": case.metrics_eligible,
        "label_kind": case.label_kind,
        "expected_in_catalog": catalog_has_model(catalog, case.expected_model),
        "expected_packshot": catalog_image_url(case.expected_model, "main") if case.expected_model else "",
        "error": None,
    }
    try:
        image = load_original(case, session, originals)
        original_path = out_dir / "images" / "originals" / f"{case.event_id}.jpg"
        save_jpeg(image, original_path)
        row["original_rel"] = original_path.relative_to(out_dir).as_posix()
        production = match_image(image, encoder, catalog, top=top)
        prod_crop = crop_image(image, production.crop)
        prod_path = out_dir / "images" / "production_crops" / f"{case.event_id}.jpg"
        save_jpeg(prod_crop, prod_path)
        prod_hits = catalog.search_models(encoder.encode(prod_crop), top=top)
        prod_info = rank_payload(prod_hits, case.expected_model)
        hero_box = candidate_hero_crop(image)
        hero_crop = crop_image(image, hero_box)
        hero_path = out_dir / "images" / "hero_crops" / f"{case.event_id}.jpg"
        save_jpeg(hero_crop, hero_path)
        hero_hits = catalog.search_models(encoder.encode(hero_crop), top=top)
        hero_info = rank_payload(hero_hits, case.expected_model)
        box = lookup_box_label(image, catalog_models) if case.event_id in BOX_LABELS else None
        expected_hit = None
        _, expected_hit = model_rank(hero_hits, case.expected_model)
        if expected_hit is not None:
            row["expected_packshot"] = catalog_image_url(
                expected_hit.model, expected_hit.best_image_type or "main"
            )
        notes = []
        if case.event_id == 1267:
            notes.append(
                f"1267 exact rank={prod_info['expected_rank_exact']} "
                f"normalized rank={prod_info['expected_rank_normalized']} "
                f"(normalized model {prod_info['normalized_model']}). "
                "35663.PO and 35663_PO are distinct catalog rows."
            )
        if case.conflicting_history:
            notes.append("Excluded from confirmed-SKU metrics: conflicting review labels.")
        row.update(
            {
                "production_reason": production.crop.reason,
                "prod_crop_rel": prod_path.relative_to(out_dir).as_posix(),
                "production_top1": prod_info["top1"],
                "production_rank_exact": prod_info["expected_rank_exact"],
                "production_rank_normalized": prod_info["expected_rank_normalized"],
                "production_packshot": prod_info["top1_packshot"],
                "in_top10_prod_exact": prod_info["in_top10_exact"],
                "hero_reason": hero_box.reason,
                "hero_crop_rel": hero_path.relative_to(out_dir).as_posix(),
                "hero_top1": hero_info["top1"],
                "hero_rank_exact": hero_info["expected_rank_exact"],
                "hero_rank_normalized": hero_info["expected_rank_normalized"],
                "hero_packshot": hero_info["top1_packshot"],
                "in_top10_hero_exact": hero_info["in_top10_exact"],
                "production": prod_info,
                "hero": hero_info,
                "expected_views": expected_view_urls(catalog, case.expected_model),
                "box_status": None if box is None else box.get("status"),
                "box_sku": None if box is None else box.get("sku"),
                "box_tokens": None if box is None else ",".join(str(x) for x in (box.get("tokens") or [])),
                "box": box,
                "notes": " ".join(notes),
            }
        )
    except Exception as exc:
        logger.exception("event %s failed", case.event_id)
        row["error"] = str(exc)
    return row


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    eligible = [row for row in rows if row.get("metrics_eligible") and not row.get("error")]
    screenshots = [row for row in eligible if row["event_id"] in SCREENSHOTS]
    recovered = [
        row
        for row in screenshots
        if row.get("in_top10_hero_exact") and not row.get("in_top10_prod_exact")
    ]
    regressions = [
        row
        for row in screenshots
        if row.get("in_top10_prod_exact") and not row.get("in_top10_hero_exact")
    ]
    box_rows = [row for row in rows if row["event_id"] in BOX_LABELS and not row.get("error")]
    box_correct = [
        row
        for row in box_rows
        if row.get("box_status") == "match"
        and row.get("expected_model")
        and normalize_model_key(row.get("box_sku")) == normalize_model_key(row.get("expected_model"))
    ]
    ocr_ok = tesseract_available()
    ranking = [row for row in eligible if row["event_id"] in CLEAN_SHOES or row["event_id"] in DAMAGED]
    return {
        "failed_images": len(rows),
        "confirmed_eligible": len(eligible),
        "excluded_conflict": [row["event_id"] for row in rows if row.get("conflicting_history")],
        "all_eligible_production_exact": recall_block(eligible, "production_rank_exact"),
        "all_eligible_production_normalized": recall_block(eligible, "production_rank_normalized"),
        "screenshot": {
            "production_exact": recall_block(screenshots, "production_rank_exact"),
            "hero_exact": recall_block(screenshots, "hero_rank_exact"),
            "production_normalized": recall_block(screenshots, "production_rank_normalized"),
            "hero_normalized": recall_block(screenshots, "hero_rank_normalized"),
            "recovered_top10_exact": len(recovered),
            "recovered_events": [row["event_id"] for row in recovered],
            "regressions_top10_exact": len(regressions),
            "regression_events": [row["event_id"] for row in regressions],
        },
        "box_label": {
            "n": len(box_rows),
            "tesseract_available": ocr_ok,
            "correct_unambiguous": len(box_correct),
            "abstain": sum(1 for row in box_rows if str(row.get("box_status") or "").startswith("abstain")),
            "events": [
                {
                    "event_id": row["event_id"],
                    "expected": row.get("expected_model"),
                    "status": row.get("box_status"),
                    "sku": row.get("box_sku"),
                    "tokens": row.get("box_tokens"),
                }
                for row in box_rows
            ],
        },
        "ranking_inspect": [
            {
                "event_id": row["event_id"],
                "expected": row.get("expected_model"),
                "prod_top1": row.get("production_top1"),
                "prod_rank_exact": row.get("production_rank_exact"),
                "prod_rank_normalized": row.get("production_rank_normalized"),
                "hero_rank_exact": row.get("hero_rank_exact"),
            }
            for row in ranking
        ],
        "event_1267": next((row.get("notes") for row in rows if row["event_id"] == 1267), None),
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    cases = failed_cases(join_review_cases(load_csv_rows(args.matches), load_csv_rows(args.reviews)))
    out_dir: Path = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    catalog = load_catalog_index()
    encoder = VisionEncoder()
    models = catalog_model_set(catalog)
    rows: list[dict[str, Any]] = []
    with requests.Session() as session:
        for case in cases:
            logger.info("experiment v2 event %s", case.event_id)
            rows.append(
                diagnose_case(
                    case,
                    encoder=encoder,
                    catalog=catalog,
                    session=session,
                    originals=args.originals,
                    out_dir=out_dir,
                    top=int(args.top),
                    catalog_models=models,
                )
            )
    metrics = summarize(rows)
    recommendation = recommend(metrics)
    write_csv(out_dir / "experiment_v2.csv", rows)
    write_html(out_dir / "experiment_v2.html", rows, metrics, recommendation)
    (out_dir / "experiment_v2.json").write_text(
        json.dumps({"metrics": metrics, "recommendation": recommendation, "rows": rows}, indent=2, default=str),
        encoding="utf-8",
    )
    return {"metrics": metrics, "recommendation": recommendation, "rows": rows}


def main(argv: list[str] | None = None) -> int:
    configure_logging()
    load_dotenv(REPO_ROOT / ".env")
    args = parse_args(argv)
    result = run(args)
    print(json.dumps({"metrics": result["metrics"], "recommendation": result["recommendation"]}, indent=2))
    print(f"wrote {args.out / 'experiment_v2.html'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
