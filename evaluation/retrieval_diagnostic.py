"""Read-only SigLIP retrieval diagnostic for failed WATI reviews (issue #3).

Does not change production matching or the verifier. Writes local CSV/HTML/crops.

Usage:
    python -m evaluation.retrieval_diagnostic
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
from embeddings.worker import configure_logging, decode_image, download_image_bytes
from evaluation.image_match import catalog_image_url
from evaluation.retrieval_cases import (
    ReviewCase,
    failed_cases,
    join_review_cases,
    load_csv_rows,
    normalize_model_key,
    s3_candidate_urls,
)

logger = logging.getLogger("retrieval_diagnostic")

DEFAULT_MATCHES = LOCAL_ROOT / "inputs" / "wati_image_matches.csv"
DEFAULT_REVIEWS = LOCAL_ROOT / "inputs" / "wati_image_reviews.csv"
DEFAULT_OUT = LOCAL_ROOT / "outputs" / "retrieval_diagnostic"
DIAGNOSTIC_TOP = 50
HISTORICAL_TOP = 10
K_VALUES = (1, 3, 5, 10, 20, 50)
CSV_FIELDS = [
    "event_id",
    "s3_key",
    "verdict",
    "label_kind",
    "expected_model",
    "predicted_model",
    "conflicting_history",
    "image_kind",
    "crop_reason",
    "shoe_isolated",
    "crop_box",
    "historical_top1",
    "historical_expected_rank",
    "historical_expected_rank_normalized",
    "diagnostic_top1",
    "diagnostic_score",
    "diagnostic_view",
    "expected_rank",
    "expected_score",
    "expected_view",
    "expected_rank_normalized",
    "full_frame_expected_rank",
    "in_top10",
    "in_top50",
    "absent_from_top50",
    "expected_in_catalog",
    "suspected_cause",
    "notes",
    "error",
]

# Visual inspection of this diagnostic run. Overrides the heuristic when the crop
# evidence is clear. Do not treat these as production matcher changes.
VISUAL_EVIDENCE: dict[int, tuple[str, str]] = {
    967: (
        "crop_isolation",
        "Crop is the WhatsApp gallery strip, not the hero on-feet panel. Full-frame also misses Top-50.",
    ),
    1041: (
        "crop_isolation",
        "Instagram story: shoe is a small region among ground clutter and app chrome; crop stayed full-frame.",
    ),
    1068: ("other", "Current crop already ranks 51604_A at 2. Historical miss was empty candidates (order/PDP routing), not SigLIP Top-10."),
    1070: ("other", "Current crop ranks 53235_007 at 1. Not a current retrieval miss."),
    1071: ("other", "Current crop ranks 52207_A at 1. Not a current retrieval miss."),
    1072: ("other", "Current crop already ranks 51604_A at 2. Not a current retrieval miss."),
    1267: (
        "similarity_ranking",
        "Clean studio packshot fills the frame (isolation correctly kept full). 35663.PO absent from Top-50; punctuation twin 35663_PO is rank 6; near-duplicate 35663_CAO is Top-1 at 0.995.",
    ),
    1379: (
        "similarity_ranking",
        "Hero packshot is isolated but the crop still includes gallery thumbnails. Labeled 53483_001 is rank 14 with the same rank on the full frame.",
    ),
    1666: (
        "similarity_ranking",
        "Facebook ad screenshot; the shoe already dominates the frame. Full-frame and production crop both miss Top-50.",
    ),
    1716: (
        "similarity_ranking",
        "On-feet photo already fills the frame. 52124_B is rank 43 on both crop and full frame.",
    ),
    1731: (
        "similarity_ranking",
        "Isolated PDP crop still includes extra thumbnails/WhatsApp. Top-1 is sister colorway 40724_AV; labeled 40724.R is absent and 40724_R is rank 49.",
    ),
    1734: (
        "crop_isolation",
        "Tall Rosario PDP screenshot; pale-panel isolation did not fire, so chrome and thumbnail grid remain in the query.",
    ),
    1735: (
        "similarity_ranking",
        "Same image as 1731: sister 40724_AV dominates; labeled 40724.R is absent from Top-50.",
    ),
    1737: (
        "crop_isolation",
        "Same tall Rosario PDP as 1734; isolation did not crop the hero packshot.",
    ),
    1746: (
        "other",
        "Shoebox label, not a product photo. SKU 47526.A is printed on the box; visual catalog search is the wrong tool.",
    ),
    1747: (
        "other",
        "Shoebox label, not a product photo. Same 47526.A box as 1746.",
    ),
    1771: (
        "similarity_ranking",
        "Macro of a damaged patent toe against a shop floor. No catalog-like view is available to crop.",
    ),
    1772: (
        "similarity_ranking",
        "Same damaged-toe close-up class as 1771. Labeled 52800_008 is absent from Top-50.",
    ),
    1773: (
        "other",
        "Shoebox label with a tiny packshot icon. 49166_012 is printed on the box and only reaches rank 23 from the whole box photo. Conflicting earlier label 69166_012.",
    ),
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Read-only WATI retrieval diagnostic")
    parser.add_argument("--matches", type=Path, default=DEFAULT_MATCHES)
    parser.add_argument("--reviews", type=Path, default=DEFAULT_REVIEWS)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--top", type=int, default=DIAGNOSTIC_TOP)
    parser.add_argument("--limit", type=int, default=0, help="Optional cap for a smoke run")
    return parser.parse_args(argv)


def model_rank(hits: list[Any], expected: str | None) -> tuple[int | None, Any]:
    needle = str(expected or "").strip()
    if not needle:
        return None, None
    for hit in hits:
        if str(getattr(hit, "model", "") or "") == needle:
            return int(hit.rank), hit
    return None, None


def model_rank_normalized(hits: list[Any], expected: str | None) -> tuple[int | None, Any]:
    needle = normalize_model_key(expected)
    if not needle:
        return None, None
    for hit in hits:
        if normalize_model_key(getattr(hit, "model", None)) == needle:
            return int(hit.rank), hit
    return None, None


def catalog_has_model(catalog: CatalogIndex, expected: str | None) -> bool:
    needle = str(expected or "").strip()
    if not needle:
        return False
    return any(row.model == needle for row in catalog.rows)


def fetch_original_bytes(s3_key: str, session: requests.Session) -> tuple[bytes, str]:
    errors: list[str] = []
    urls = s3_candidate_urls(s3_key)
    if not urls:
        raise FileNotFoundError("missing s3_key")
    for url in urls:
        try:
            return download_image_bytes(url, session), url
        except FileNotFoundError:
            errors.append(f"{url}: not found")
        except Exception as exc:
            errors.append(f"{url}: {exc}")
    raise FileNotFoundError("; ".join(errors))


def save_jpeg(image: Image.Image, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rgb = image.convert("RGB")
    rgb.save(path, format="JPEG", quality=90)


def hit_payload(hit: Any) -> dict[str, Any]:
    return {
        "rank": int(hit.rank),
        "model": hit.model,
        "score": float(hit.model_score),
        "view": hit.best_image_type,
        "packshot": catalog_image_url(hit.model, hit.best_image_type or "main"),
    }


def suspect_cause(row: dict[str, Any]) -> str:
    """Heuristic fallback. Visual evidence overrides this in apply_visual_evidence."""
    if row.get("error"):
        return "undetermined"
    if row.get("label_kind") != "confirmed_sku":
        return "other"
    if bool(row.get("in_top10")):
        return "other"
    kind = str(row.get("image_kind") or "")
    if kind in {"order", "delivery_notice", "garbage"}:
        return "other"
    isolated = bool(row.get("shoe_isolated"))
    crop_reason = str(row.get("crop_reason") or "")
    expected_rank = row.get("expected_rank")
    full_rank = row.get("full_frame_expected_rank")
    if (
        isolated
        and full_rank is not None
        and (expected_rank is None or int(full_rank) + 2 < int(expected_rank))
        and int(full_rank) <= HISTORICAL_TOP
    ):
        return "crop_isolation"
    if not isolated and crop_reason == "full":
        if expected_rank is not None and full_rank is not None and int(expected_rank) == int(full_rank):
            return "similarity_ranking"
        return "crop_isolation"
    if not bool(row.get("in_top50")):
        return "similarity_ranking"
    if expected_rank is not None and int(expected_rank) > HISTORICAL_TOP:
        return "similarity_ranking"
    return "undetermined"


def apply_visual_evidence(row: dict[str, Any]) -> dict[str, Any]:
    event_id = int(row["event_id"])
    if event_id in VISUAL_EVIDENCE:
        cause, notes = VISUAL_EVIDENCE[event_id]
        row["suspected_cause"] = cause
        row["notes"] = notes
    else:
        row.setdefault("notes", "")
    return row


def recall_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    scored = [
        row
        for row in rows
        if row.get("label_kind") == "confirmed_sku" and not row.get("error")
    ]
    n = len(scored)
    metrics: dict[str, Any] = {
        "confirmed_failed": n,
        "failed_images": len(rows),
        "errors": sum(1 for row in rows if row.get("error")),
        "ambiguous_failed": sum(1 for row in rows if row.get("label_kind") == "ambiguous"),
        "denominator": n,
        "denominator_note": "confirmed SKU labels with a readable original image",
    }
    for k in K_VALUES:
        hits = 0
        for row in scored:
            rank = row.get("expected_rank")
            if rank is not None and int(rank) <= k:
                hits += 1
        metrics[f"recall@{k}"] = round(hits / n, 4) if n else None
        metrics[f"hits@{k}"] = hits
    metrics["absent_from_top50"] = sum(1 for row in scored if row.get("absent_from_top50"))
    causes: dict[str, int] = {}
    for row in scored:
        cause = str(row.get("suspected_cause") or "undetermined")
        causes[cause] = causes.get(cause, 0) + 1
    metrics["suspected_causes"] = causes
    return metrics


def next_experiment(metrics: dict[str, Any]) -> str:
    n = int(metrics.get("denominator") or 0)
    recall10 = metrics.get("recall@10")
    recall50 = metrics.get("recall@50")
    if n == 0:
        return "No confirmed SKU failures were scored. Inspect download errors before changing retrieval."
    return (
        "Next experiment (do not change SigLIP, MATCH_VERIFY_TOP, or the verifier yet): "
        "an isolation ablation on screenshot/PDP cases only — for 967, 1041, 1379, 1731/1735, "
        "1734/1737 encode (a) the production crop, (b) the full frame, (c) a tight hero packshot "
        "crop with chrome/WhatsApp/thumbnails removed. Measure whether the labeled SKU enters Top-10. "
        "Exclude box-label images (1746/1747/1773) and the already-recovered PDPs (1068-1072). "
        f"If hero crops recover those SKUs, change isolation; if not, the following experiment is "
        f"near-duplicate ranking (1267, 1716, 1731/1735). Confirmed Recall@10={recall10}, "
        f"Recall@50={recall50}, n={n}."
    )


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in CSV_FIELDS})


def _img(src: str, alt: str) -> str:
    return (
        f'<img src="{escape(src, quote=True)}" alt="{escape(alt)}" '
        'width="180" height="180" '
        'style="width:180px;height:180px;object-fit:contain;background:#eee;border:1px solid #ddd"/>'
    )


def write_html(
    path: Path,
    rows: list[dict[str, Any]],
    metrics: dict[str, Any],
    proposal: str,
) -> None:
    cards: list[str] = []
    for row in rows:
        event_id = row["event_id"]
        expected = row.get("expected_model") or ""
        top1 = row.get("diagnostic_top1") or ""
        cause = row.get("suspected_cause") or ""
        original = row.get("original_rel") or ""
        crop = row.get("crop_rel") or ""
        expected_pack = row.get("expected_packshot") or ""
        returned_pack = row.get("diagnostic_packshot") or ""
        title = f"#{event_id} {row.get('label_kind')} · {cause}"
        triple = (
            f"<div>{_img(original, 'original')}<div>original</div></div>"
            f"<div>{_img(crop, 'crop')}<div>crop {escape(str(row.get('crop_reason') or ''))}</div></div>"
            f"<div>{_img(expected_pack, expected) if expected_pack else ''}"
            f"<div>expected {escape(expected or '—')}</div></div>"
            f"<div>{_img(returned_pack, top1) if returned_pack else ''}"
            f"<div>diagnostic top1 {escape(top1 or '—')}</div></div>"
        )
        cand_html = ""
        for hit in row.get("diagnostic_candidates") or []:
            cand_html += (
                "<div>"
                f"{_img(hit['packshot'], hit['model'])}"
                f"<div>#{hit['rank']} {escape(hit['model'])} {hit['view']} {hit['score']:.3f}</div>"
                "</div>"
            )
        hist = row.get("historical_candidates") or []
        hist_text = ", ".join(
            f"{item.get('model')}@{index}"
            for index, item in enumerate(hist[:HISTORICAL_TOP], start=1)
        )
        cards.append(
            "<article style='border:1px solid #ddd;padding:12px;margin:0 0 20px 0'>"
            f"<h3>{escape(title)}</h3>"
            f"<div style='display:flex;gap:12px;flex-wrap:wrap'>{triple}</div>"
            "<h4>Diagnostic Top-8</h4>"
            f"<div style='display:flex;gap:8px;flex-wrap:wrap'>{cand_html}</div>"
            "<p>"
            f"expected_rank={row.get('expected_rank')} "
            f"expected_rank_normalized={row.get('expected_rank_normalized')} "
            f"full_frame_rank={row.get('full_frame_expected_rank')} "
            f"historical_rank={row.get('historical_expected_rank')} "
            f"image_kind={escape(str(row.get('image_kind') or ''))} "
            f"isolated={row.get('shoe_isolated')} "
            f"in_top10={row.get('in_top10')} in_top50={row.get('in_top50')} "
            f"conflict={row.get('conflicting_history')} "
            f"error={escape(str(row.get('error') or ''))}"
            "</p>"
            f"<p>{escape(str(row.get('notes') or ''))}</p>"
            f"<p>historical Top-10: {escape(hist_text or 'unavailable')}</p>"
            "</article>"
        )
    recall_bits = " · ".join(
        f"Recall@{k} {metrics.get(f'recall@{k}')} ({metrics.get(f'hits@{k}')}/{metrics.get('denominator')})"
        for k in K_VALUES
    )
    html = f"""<!doctype html>
<html><head><meta charset="utf-8"/><title>WATI retrieval diagnostic</title></head>
<body style="font-family:sans-serif;max-width:1200px;margin:24px">
<h1>WATI retrieval diagnostic</h1>
<p>Read-only. Production matcher and verifier were not changed. Diagnostic catalog search is Top-{DIAGNOSTIC_TOP}; production evaluation stays Top-10.</p>
<p>Failed images: {metrics.get('failed_images')} · confirmed SKU scored: {metrics.get('denominator')} · ambiguous: {metrics.get('ambiguous_failed')} · errors: {metrics.get('errors')}</p>
<p>{escape(str(metrics.get('denominator_note') or ''))}</p>
<p>{escape(recall_bits)}</p>
<p>Absent from Top-50: {metrics.get('absent_from_top50')} · causes: {escape(json.dumps(metrics.get('suspected_causes') or {}))}</p>
<h2>Proposed next experiment</h2>
<p>{escape(proposal)}</p>
{''.join(cards)}
</body></html>
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(html, encoding="utf-8")


def diagnose_case(
    case: ReviewCase,
    *,
    encoder: VisionEncoder,
    catalog: CatalogIndex,
    session: requests.Session,
    out_dir: Path,
    top: int,
) -> dict[str, Any]:
    originals = out_dir / "images" / "originals"
    crops = out_dir / "images" / "crops"
    row: dict[str, Any] = {
        "event_id": case.event_id,
        "s3_key": case.s3_key,
        "verdict": case.verdict,
        "label_kind": case.label_kind,
        "expected_model": case.expected_model,
        "predicted_model": case.predicted_model,
        "conflicting_history": case.conflicting_history,
        "historical_candidates": [
            {"model": item.get("model"), "score": item.get("score")}
            for item in case.historical_candidates[:HISTORICAL_TOP]
        ],
        "historical_top1": (
            case.historical_candidates[0].get("model") if case.historical_candidates else None
        ),
        "historical_expected_rank": case.historical_expected_rank,
        "historical_expected_rank_normalized": case.historical_expected_rank_normalized,
        "expected_in_catalog": catalog_has_model(catalog, case.expected_model),
        "expected_packshot": catalog_image_url(case.expected_model, "main")
        if case.expected_model
        else "",
        "error": None,
    }
    try:
        raw, source_url = fetch_original_bytes(case.s3_key, session)
        image = decode_image(raw)
        original_path = originals / f"{case.event_id}.jpg"
        save_jpeg(image, original_path)
        row["source_url"] = source_url
        row["original_rel"] = original_path.relative_to(out_dir).as_posix()
        result = match_image(image, encoder, catalog, top=top)
        crop = crop_image(image, result.crop)
        crop_path = crops / f"{case.event_id}.jpg"
        save_jpeg(crop, crop_path)
        row["crop_rel"] = crop_path.relative_to(out_dir).as_posix()
        row["image_kind"] = result.image_kind
        row["crop_reason"] = result.crop.reason
        row["shoe_isolated"] = result.shoe_isolated
        row["crop_box"] = json.dumps(result.crop.as_list())
        query = encoder.encode(crop)
        hits = catalog.search_models(query, top=top)
        full_hits = catalog.search_models(encoder.encode(image), top=top)
        expected_rank, expected_hit = model_rank(hits, case.expected_model)
        norm_rank, norm_hit = model_rank_normalized(hits, case.expected_model)
        full_rank, _ = model_rank(full_hits, case.expected_model)
        top1 = hits[0] if hits else None
        if expected_hit is not None:
            row["expected_packshot"] = catalog_image_url(
                expected_hit.model, expected_hit.best_image_type or "main"
            )
        row.update(
            {
                "diagnostic_top1": top1.model if top1 else None,
                "diagnostic_score": float(top1.model_score) if top1 else None,
                "diagnostic_view": top1.best_image_type if top1 else None,
                "diagnostic_packshot": catalog_image_url(
                    top1.model, top1.best_image_type or "main"
                )
                if top1
                else "",
                "expected_rank": expected_rank,
                "expected_score": float(expected_hit.model_score) if expected_hit else None,
                "expected_view": expected_hit.best_image_type if expected_hit else None,
                "expected_rank_normalized": norm_rank,
                "normalized_model": getattr(norm_hit, "model", None) if norm_hit else None,
                "full_frame_expected_rank": full_rank,
                "in_top10": expected_rank is not None and expected_rank <= HISTORICAL_TOP,
                "in_top50": expected_rank is not None and expected_rank <= top,
                "absent_from_top50": expected_rank is None,
                "diagnostic_candidates": [hit_payload(hit) for hit in hits[:8]],
            }
        )
        row["suspected_cause"] = suspect_cause(row)
        apply_visual_evidence(row)
    except Exception as exc:
        logger.exception("event %s failed", case.event_id)
        row["error"] = str(exc)
        row["suspected_cause"] = "undetermined"
        row["in_top10"] = False
        row["in_top50"] = False
        row["absent_from_top50"] = True
        apply_visual_evidence(row)
    return row


def run(args: argparse.Namespace) -> dict[str, Any]:
    matches = load_csv_rows(args.matches)
    reviews = load_csv_rows(args.reviews)
    cases = failed_cases(join_review_cases(matches, reviews))
    if args.limit:
        cases = cases[: int(args.limit)]
    out_dir: Path = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    catalog = load_catalog_index()
    encoder = VisionEncoder()
    rows: list[dict[str, Any]] = []
    with requests.Session() as session:
        for case in cases:
            logger.info("diagnosing event %s", case.event_id)
            rows.append(
                diagnose_case(
                    case,
                    encoder=encoder,
                    catalog=catalog,
                    session=session,
                    out_dir=out_dir,
                    top=int(args.top),
                )
            )
    metrics = recall_metrics(rows)
    proposal = next_experiment(metrics)
    write_csv(out_dir / "retrieval_diagnostic.csv", rows)
    write_html(out_dir / "retrieval_diagnostic.html", rows, metrics, proposal)
    (out_dir / "retrieval_diagnostic.json").write_text(
        json.dumps({"metrics": metrics, "next_experiment": proposal, "rows": rows}, indent=2),
        encoding="utf-8",
    )
    return {"metrics": metrics, "next_experiment": proposal, "rows": rows}


def main(argv: list[str] | None = None) -> int:
    configure_logging()
    load_dotenv(REPO_ROOT / ".env")
    args = parse_args(argv)
    result = run(args)
    metrics = result["metrics"]
    print(json.dumps({"metrics": metrics, "next_experiment": result["next_experiment"]}, indent=2))
    print(f"wrote {args.out / 'retrieval_diagnostic.html'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
