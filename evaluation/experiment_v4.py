"""Issue #3 experiment v4: GPT-4.1 vs GPT-5.6 on identical screenshots.

Usage:
    python -m evaluation.experiment_v4
"""

from __future__ import annotations

import argparse
import csv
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
from embeddings.isolate import CropBox, crop_image
from embeddings.match_image import decide_match, match_image, match_result_to_dict
from embeddings.verifier import JSON_SCHEMA, crop_jpeg_base64
from embeddings.vision_encoder import VisionEncoder
from embeddings.worker import configure_logging, decode_image, download_image_bytes
from evaluation.experiment_v2 import rank_payload, recall_block
from evaluation.gpt_crop import CROP_PROMPT, CROP_SCHEMA, parse_gpt_crop
from evaluation.image_match import catalog_image_url
from evaluation.retrieval_cases import load_csv_rows
from evaluation.retrieval_diagnostic import (
    DEFAULT_MATCHES,
    DEFAULT_OUT,
    fetch_original_bytes,
    save_jpeg,
)
from evaluation.v4_set import in_pool, load_screenshot_rows, verifier_outcome

logger = logging.getLogger("experiment_v4")

OUT_DIR = DEFAULT_OUT / "experiment_v4"
V3_CSV = DEFAULT_OUT / "experiment_v3" / "per_image.csv"
V3_ORIGINALS = DEFAULT_OUT / "experiment_v3" / "images" / "originals"
CRM_ROOT = Path(r"C:\Users\LENOVO\node-projects\pretty-ballerinas\pretty-crm-api")
BASELINE_MODEL = "gpt-4.1"
CANDIDATE_MODEL = "gpt-5.6"
ORIGINAL_FOLDERS = (
    V3_ORIGINALS,
    DEFAULT_OUT / "experiment_v2" / "images" / "originals",
    DEFAULT_OUT / "images" / "originals",
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Issue #3 experiment v4 GPT-4.1 vs GPT-5.6")
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    parser.add_argument("--v3-csv", type=Path, default=V3_CSV)
    parser.add_argument("--originals", type=Path, default=V3_ORIGINALS)
    parser.add_argument("--matches", type=Path, default=DEFAULT_MATCHES)
    parser.add_argument("--verify-top", type=int, default=10)
    parser.add_argument("--skip-gpt", action="store_true")
    parser.add_argument("--reuse-gpt", action="store_true", help="Reuse crop/verifier jsonl; retry failed calls only")
    parser.add_argument("--limit", type=int, default=0)
    return parser.parse_args(argv)


def jpeg_base64(image: Image.Image) -> str:
    import base64

    buffer = BytesIO()
    image.convert("RGB").save(buffer, format="JPEG", quality=85)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def s3_keys_by_event(path: Path) -> dict[int, str]:
    mapping: dict[int, str] = {}
    for row in load_csv_rows(path):
        try:
            event_id = int(str(row.get("event_id") or "0"))
        except ValueError:
            continue
        key = str(row.get("s3_key") or "").strip()
        if event_id and key:
            mapping[event_id] = key
    return mapping


def load_original(
    event_id: int,
    originals: Path,
    session: requests.Session,
    s3_key: str | None,
) -> Image.Image:
    folders = [originals, *ORIGINAL_FOLDERS]
    for folder in folders:
        cached = folder / f"{event_id}.jpg"
        if cached.is_file():
            return decode_image(cached.read_bytes())
    if not s3_key:
        raise FileNotFoundError(f"missing original for event {event_id}")
    raw, _url = fetch_original_bytes(s3_key, session)
    return decode_image(raw)


def fill_verifier_prompt(
    verifier: dict[str, Any],
    crop_b64: str,
    session: requests.Session,
    cache: dict[str, str],
) -> list[dict[str, Any]]:
    urls: dict[str, str] = {}
    for item in verifier.get("images") or []:
        slot = str(item.get("slot") or "")
        if not slot:
            continue
        if item.get("kind") == "crop":
            urls[slot] = f"data:image/jpeg;base64,{crop_b64}"
            continue
        url = str(item.get("url") or "")
        if not url:
            continue
        if url not in cache:
            try:
                raw = download_image_bytes(url, session)
            except FileNotFoundError:
                logger.warning("packshot missing %s", url)
                continue
            cache[url] = jpeg_base64(decode_image(raw))
        if url in cache:
            urls[slot] = f"data:image/jpeg;base64,{cache[url]}"

    def fill(part: Any) -> Any:
        if isinstance(part, list):
            return [fill(item) for item in part]
        if not isinstance(part, dict):
            return part
        if part.get("type") == "input_image" and part.get("slot"):
            data = urls.get(str(part["slot"]))
            if not data:
                return {"type": "input_text", "text": f"(missing image {part['slot']})"}
            return {"type": "input_image", "image_url": data}
        if "content" in part:
            return {**part, "content": fill(part["content"])}
        return part

    return fill(verifier.get("prompt") or [])


def write_jsonl(path: Path, jobs: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for job in jobs:
            handle.write(json.dumps(job) + "\n")


def read_jsonl(path: Path) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    if not path.is_file():
        return rows
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        rows[str(item.get("id") or "")] = item
    return rows


def merge_jsonl(path: Path, rows: dict[str, dict[str, Any]]) -> None:
    existing = read_jsonl(path)
    existing.update(rows)
    write_jsonl(path, list(existing.values()))


def run_jobs(jobs: list[dict[str, Any]], jobs_path: Path, out_path: Path) -> dict[str, dict[str, Any]]:
    if not jobs:
        return read_jsonl(out_path)
    write_jsonl(jobs_path, jobs)
    completed = subprocess.run(
        ["node", str(REPO_ROOT / "evaluation" / "crm_vision_ab.js"), str(jobs_path), str(out_path)],
        cwd=str(CRM_ROOT),
        check=False,
    )
    if completed.returncode != 0:
        logger.error("crm_vision_ab failed rc=%s", completed.returncode)
    return read_jsonl(out_path)


def retry_failed_jobs(jobs_path: Path, results_path: Path) -> dict[str, dict[str, Any]]:
    results = read_jsonl(results_path)
    failed_ids = {
        key
        for key, item in results.items()
        if item.get("error") or (item.get("parsed") is None and not item.get("error"))
    }
    if not failed_ids or not jobs_path.is_file():
        return results
    failed_jobs = [
        json.loads(line)
        for line in jobs_path.read_text(encoding="utf-8").splitlines()
        if line.strip() and json.loads(line).get("id") in failed_ids
    ]
    if not failed_jobs:
        return results
    logger.info("retrying %s failed GPT jobs from %s", len(failed_jobs), jobs_path.name)
    retry_jobs = jobs_path.with_name(jobs_path.stem + "_retry.jsonl")
    retry_out = results_path.with_name(results_path.stem + "_retry.jsonl")
    retried = run_jobs(failed_jobs, retry_jobs, retry_out)
    results.update(retried)
    merge_jsonl(results_path, results)
    return results


def probe_ok(probe: dict[str, Any], model: str) -> bool:
    return any(item.get("model") == model and item.get("ok") for item in probe.get("probes") or [])


def usage_tokens(blob: Any) -> tuple[int, int]:
    if not isinstance(blob, dict):
        return 0, 0
    inbound = blob.get("input_tokens") or blob.get("inputTokens") or 0
    outbound = blob.get("output_tokens") or blob.get("outputTokens") or 0
    return int(inbound or 0), int(outbound or 0)


def recommend(metrics: dict[str, Any]) -> str:
    probe = metrics.get("models") or {}
    verifier = metrics.get("verifier") or {}
    crop = metrics.get("crop") or {}
    configured = probe.get("configured") or {}
    lines = [
        f"Configured watiImageIdentity={configured.get('watiImageIdentity')}. "
        f"Pretty chats PRETTY_MODEL={configured.get('PRETTY_MODEL')}.",
        f"API probes: gpt-4.1={probe.get('gpt41_ok')} gpt-5.6={probe.get('gpt56_ok')} "
        f"gpt-5.6-luna={probe.get('luna_ok')}. This A/B used {BASELINE_MODEL} vs {CANDIDATE_MODEL} "
        "(not luna). No silent substitution.",
        f"Verifier unique screenshots n={verifier.get('n')}: "
        f"4.1 correct={verifier.get('gpt41_correct')} false_accept={verifier.get('gpt41_false_accept')} "
        f"abstain={verifier.get('gpt41_abstain')}; "
        f"5.6 correct={verifier.get('gpt56_correct')} false_accept={verifier.get('gpt56_false_accept')} "
        f"abstain={verifier.get('gpt56_abstain')}.",
        f"In-pool accuracy 4.1={verifier.get('gpt41_in_pool_accuracy')} "
        f"5.6={verifier.get('gpt56_in_pool_accuracy')}.",
        f"Crop Recall@10 unique: production={crop.get('production_recall@10')} "
        f"gpt-4.1={crop.get('gpt41_recall@10')} gpt-5.6={crop.get('gpt56_recall@10')} "
        f"5.6 recovered={crop.get('gpt56_recovered')} 5.6 regressions={crop.get('gpt56_regressions')}.",
        "n=22 unique screenshots is a small paired sample; treat accuracy deltas as directional, not a production SLA.",
    ]
    v_better = int(verifier.get("gpt56_correct") or 0) > int(verifier.get("gpt41_correct") or 0) and int(
        verifier.get("gpt56_false_accept") or 0
    ) <= int(verifier.get("gpt41_false_accept") or 0)
    c_better = bool(crop.get("gpt56_recovered") or []) and not (crop.get("gpt56_regressions") or [])
    if v_better and c_better:
        decision = "both"
        lines.append("Guarded rollout could consider GPT-5.6 for verifier and GPT-guided screenshot crop.")
    elif v_better:
        decision = "verifier_gpt-5.6"
        lines.append("Smallest change: switch identity verifier to gpt-5.6 only. Do not change crop.")
    elif c_better:
        decision = "gpt_screenshot_crop"
        lines.append("Smallest change: GPT-5.6 screenshot crop into existing SigLIP. Keep verifier on gpt-4.1.")
    else:
        decision = "neither"
        lines.append("Do not switch production to GPT-5.6 from this run.")
    lines.append(f"Decision gate: {decision}. Stop for review. No production model switch.")
    return "\n".join(lines)


def write_html(path: Path, rows: list[dict[str, Any]], metrics: dict[str, Any], recommendation: str) -> None:
    cards = []
    for row in rows:
        cards.append(
            "<article style='border:1px solid #ddd;padding:10px;margin:0 0 16px 0'>"
            f"<h3>#{row['event_id']} {escape(str(row.get('stratum') or ''))} "
            f"expected {escape(str(row.get('expected_raw') or ''))}</h3>"
            "<div style='display:flex;gap:8px;flex-wrap:wrap'>"
            f"<div><img src='{escape(str(row.get('original_rel') or ''), quote=True)}' width='140' height='140' "
            "style='object-fit:contain;width:140px;height:140px;background:#eee'/><div>original</div></div>"
            f"<div><img src='{escape(str(row.get('prod_crop_rel') or ''), quote=True)}' width='140' height='140' "
            "style='object-fit:contain;width:140px;height:140px;background:#eee'/><div>prod crop</div></div>"
            f"<div><img src='{escape(str(row.get('gpt41_crop_rel') or ''), quote=True)}' width='140' height='140' "
            "style='object-fit:contain;width:140px;height:140px;background:#eee'/><div>4.1 crop</div></div>"
            f"<div><img src='{escape(str(row.get('gpt56_crop_rel') or ''), quote=True)}' width='140' height='140' "
            "style='object-fit:contain;width:140px;height:140px;background:#eee'/><div>5.6 crop</div></div>"
            f"<div><img src='{escape(str(row.get('expected_packshot') or ''), quote=True)}' width='140' height='140' "
            "style='object-fit:contain;width:140px;height:140px;background:#eee'/><div>expected</div></div>"
            "</div>"
            "<p>"
            f"pool={row.get('in_pool')} prod_rank={row.get('prod_rank_norm')} "
            f"crop4.1={row.get('gpt41_crop_rank_norm')} crop5.6={row.get('gpt56_crop_rank_norm')} "
            f"ver4.1={escape(str(row.get('gpt41_verifier') or ''))} "
            f"ver5.6={escape(str(row.get('gpt56_verifier') or ''))}"
            "</p></article>"
        )
    path.write_text(
        "<!doctype html><html><head><meta charset='utf-8'/><title>experiment v4</title></head>"
        "<body style='font-family:sans-serif;max-width:1200px;margin:24px'>"
        "<h1>Experiment V4 — GPT-4.1 vs GPT-5.6 screenshots</h1>"
        f"<pre>{escape(recommendation)}</pre>"
        f"<pre>{escape(json.dumps(metrics, indent=2))}</pre>"
        + "".join(cards)
        + "</body></html>",
        encoding="utf-8",
    )


def summarize(rows: list[dict[str, Any]], probe: dict[str, Any]) -> dict[str, Any]:
    n = len(rows)

    def count(key: str, value: str) -> int:
        return sum(1 for row in rows if row.get(key) == value)

    def in_pool_acc(key: str) -> float | None:
        pool = [row for row in rows if row.get("in_pool")]
        if not pool:
            return None
        return round(sum(1 for row in pool if row.get(key) == "correct") / len(pool), 4)

    recovered56 = [
        row["event_id"]
        for row in rows
        if row.get("gpt56_crop_in_top10") and not row.get("prod_in_top10")
    ]
    regress56 = [
        row["event_id"]
        for row in rows
        if row.get("prod_in_top10") and not row.get("gpt56_crop_in_top10")
    ]
    tokens = {
        "gpt-4.1": {"input_tokens": 0, "output_tokens": 0, "calls": 0},
        "gpt-5.6": {"input_tokens": 0, "output_tokens": 0, "calls": 0},
    }
    latency: dict[str, list[int]] = {"gpt-4.1": [], "gpt-5.6": []}
    for row in rows:
        for usage_key, model in (("gpt41_usage", "gpt-4.1"), ("gpt56_usage", "gpt-5.6")):
            blob = row.get(usage_key) or {}
            for part in ("verifier", "crop"):
                inbound, outbound = usage_tokens(blob.get(part))
                if inbound or outbound:
                    tokens[model]["input_tokens"] += inbound
                    tokens[model]["output_tokens"] += outbound
                    tokens[model]["calls"] += 1
        for ms_key, model in (("gpt41_ms", "gpt-4.1"), ("gpt56_ms", "gpt-5.6")):
            if row.get(ms_key):
                latency[model].append(int(row[ms_key]))
    configured = (probe.get("configured") or {}) if probe else {}
    return {
        "models": {
            "configured": {
                "watiImageIdentity": configured.get("watiImageIdentity"),
                "PRETTY_MODEL": configured.get("PRETTY_MODEL"),
                "DEFAULT_MODEL": configured.get("DEFAULT_MODEL"),
            },
            "baseline": BASELINE_MODEL,
            "candidate": CANDIDATE_MODEL,
            "gpt41_ok": probe_ok(probe, "gpt-4.1"),
            "gpt56_ok": probe_ok(probe, "gpt-5.6"),
            "luna_ok": probe_ok(probe, "gpt-5.6-luna"),
            "probe": probe,
            "prompt": "embeddings.verifier.DEVELOPER_PROMPT + JSON_SCHEMA; crop uses evaluation.gpt_crop",
        },
        "n_unique_screenshots": n,
        "by_stratum": {
            name: sum(1 for row in rows if row.get("stratum") == name)
            for name in ("website", "social", "screenshot_other")
        },
        "verifier": {
            "n": n,
            "gpt41_correct": count("gpt41_verifier", "correct"),
            "gpt41_false_accept": count("gpt41_verifier", "false_accept"),
            "gpt41_abstain": count("gpt41_verifier", "abstain"),
            "gpt56_correct": count("gpt56_verifier", "correct"),
            "gpt56_false_accept": count("gpt56_verifier", "false_accept"),
            "gpt56_abstain": count("gpt56_verifier", "abstain"),
            "in_pool": sum(1 for row in rows if row.get("in_pool")),
            "gpt41_in_pool_accuracy": in_pool_acc("gpt41_verifier"),
            "gpt56_in_pool_accuracy": in_pool_acc("gpt56_verifier"),
        },
        "crop": {
            "production_recall@10": recall_block(rows, "prod_rank_norm").get("recall@10"),
            "gpt41_recall@10": recall_block(rows, "gpt41_crop_rank_norm").get("recall@10"),
            "gpt56_recall@10": recall_block(rows, "gpt56_crop_rank_norm").get("recall@10"),
            "gpt41_valid_crops": sum(1 for row in rows if row.get("gpt41_crop_valid")),
            "gpt56_valid_crops": sum(1 for row in rows if row.get("gpt56_crop_valid")),
            "gpt56_recovered": recovered56,
            "gpt56_regressions": regress56,
            "recall_production": recall_block(rows, "prod_rank_norm"),
            "recall_gpt41_crop": recall_block(rows, "gpt41_crop_rank_norm"),
            "recall_gpt56_crop": recall_block(rows, "gpt56_crop_rank_norm"),
        },
        "usage": tokens,
        "latency_ms": {
            model: {
                "n": len(values),
                "mean": round(sum(values) / len(values), 1) if values else None,
                "min": min(values) if values else None,
                "max": max(values) if values else None,
            }
            for model, values in latency.items()
        },
    }


def crop_job(event_id: int, model: str, image: Image.Image) -> dict[str, Any]:
    full = CropBox(0, 0, image.size[0], image.size[1], "full")
    return {
        "id": f"crop-{model}-{event_id}",
        "model": model,
        "jsonSchema": CROP_SCHEMA,
        "prompt": [
            {"role": "developer", "content": CROP_PROMPT},
            {
                "role": "user",
                "content": [
                    {
                        "type": "input_text",
                        "text": (
                            f"Event {event_id}. Image size {image.size[0]}x{image.size[1]}. "
                            "Return a 0-1 crop box of the main product image, or found_product_image=false."
                        ),
                    },
                    {
                        "type": "input_image",
                        "image_url": f"data:image/jpeg;base64,{crop_jpeg_base64(image, full)}",
                    },
                ],
            },
        ],
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    out_dir: Path = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    probe_path = out_dir / "model_probe.json"
    subprocess.run(
        ["node", str(REPO_ROOT / "evaluation" / "crm_probe_models.js"), str(probe_path)],
        cwd=str(REPO_ROOT),
        check=False,
    )
    probe = json.loads(probe_path.read_text(encoding="utf-8")) if probe_path.is_file() else {}
    if not probe_ok(probe, CANDIDATE_MODEL):
        text = (
            f"{CANDIDATE_MODEL} is not available on this API key. "
            "Failing visibly; not substituting another model.\n"
        )
        (out_dir / "recommendation.md").write_text(text, encoding="utf-8")
        raise RuntimeError(text.strip())

    screens = load_screenshot_rows(args.v3_csv)
    if args.limit:
        screens = screens[: int(args.limit)]
    s3_map = s3_keys_by_event(args.matches)
    catalog = load_catalog_index()
    encoder = VisionEncoder()
    session = requests.Session()
    packshot_cache: dict[str, str] = {}
    rows: list[dict[str, Any]] = []
    crop_jobs: list[dict[str, Any]] = []
    verifier_jobs: list[dict[str, Any]] = []
    originals: dict[int, Image.Image] = {}

    for item in screens:
        event_id = int(item["event_id"])
        image = load_original(event_id, args.originals, session, s3_map.get(event_id))
        originals[event_id] = image
        save_jpeg(image, out_dir / "images" / "originals" / f"{event_id}.jpg")
        result = match_image(image, encoder, catalog, top=50)
        payload = match_result_to_dict(
            result,
            image_size=image.size,
            image=image,
            catalog=catalog,
            verify_top=int(args.verify_top),
        )
        prod_crop = crop_image(image, result.crop)
        save_jpeg(prod_crop, out_dir / "images" / "production_crops" / f"{event_id}.jpg")
        prod_rank = rank_payload(result.candidates, item.get("expected_raw"))
        expected = item.get("expected_raw")
        crop_b64 = payload["preprocessing"].get("crop_jpeg_base64") or crop_jpeg_base64(image, result.crop)
        row = {
            "event_id": event_id,
            "stratum": item.get("stratum"),
            "expected_raw": expected,
            "expected_normalized": item.get("expected_normalized"),
            "image_sha256": item.get("image_sha256"),
            "in_pool": in_pool(payload.get("candidates") or [], expected),
            "prod_rank_norm": prod_rank["expected_rank_normalized"],
            "prod_in_top10": prod_rank["in_top10_normalized"],
            "production_top1": prod_rank["top1"],
            "original_rel": f"images/originals/{event_id}.jpg",
            "prod_crop_rel": f"images/production_crops/{event_id}.jpg",
            "expected_packshot": catalog_image_url(expected, "main") if expected else "",
            "candidates": payload.get("candidates") or [],
            "width": image.size[0],
            "height": image.size[1],
        }
        rows.append(row)
        for model in (BASELINE_MODEL, CANDIDATE_MODEL):
            crop_jobs.append(crop_job(event_id, model, image))
        verifier = payload.get("verifier")
        if verifier and crop_b64 and not args.reuse_gpt and not args.skip_gpt:
            filled = fill_verifier_prompt(verifier, crop_b64, session, packshot_cache)
            for model in (BASELINE_MODEL, CANDIDATE_MODEL):
                verifier_jobs.append(
                    {
                        "id": f"ver-{model}-{event_id}",
                        "model": model,
                        "jsonSchema": JSON_SCHEMA,
                        "prompt": filled,
                    }
                )

    crop_path = out_dir / "crop_results.jsonl"
    ver_path = out_dir / "verifier_results.jsonl"
    if args.skip_gpt:
        crop_out = read_jsonl(crop_path)
        ver_out = read_jsonl(ver_path)
    elif args.reuse_gpt:
        crop_out = retry_failed_jobs(out_dir / "crop_jobs.jsonl", crop_path)
        ver_out = retry_failed_jobs(out_dir / "verifier_jobs.jsonl", ver_path)
    else:
        crop_out = run_jobs(crop_jobs, out_dir / "crop_jobs.jsonl", crop_path)
        ver_out = run_jobs(verifier_jobs, out_dir / "verifier_jobs.jsonl", ver_path)
        crop_out = retry_failed_jobs(out_dir / "crop_jobs.jsonl", crop_path)
        ver_out = retry_failed_jobs(out_dir / "verifier_jobs.jsonl", ver_path)

    for row in rows:
        event_id = int(row["event_id"])
        image = originals[event_id]
        expected = row["expected_raw"]
        usage_blob = {BASELINE_MODEL: {}, CANDIDATE_MODEL: {}}
        specs = (
            (BASELINE_MODEL, "gpt41"),
            (CANDIDATE_MODEL, "gpt56"),
        )
        logger.info("scoring event %s", event_id)
        print(f"scoring event {event_id}", flush=True)
        for model, prefix in specs:
            crop_res = crop_out.get(f"crop-{model}-{event_id}") or {}
            box = parse_gpt_crop(crop_res.get("parsed"), image.size[0], image.size[1])
            row[f"{prefix}_crop_valid"] = box is not None
            row[f"{prefix}_crop_error"] = crop_res.get("error")
            if box is not None:
                cropped = crop_image(image, box)
                dest = out_dir / "images" / f"{prefix}_crops" / f"{event_id}.jpg"
                save_jpeg(cropped, dest)
                row[f"{prefix}_crop_rel"] = dest.relative_to(out_dir).as_posix()
                hits = catalog.search_models(encoder.encode(cropped), top=50)
                ranked = rank_payload(hits, expected)
                row[f"{prefix}_crop_rank_norm"] = ranked["expected_rank_normalized"]
                row[f"{prefix}_crop_in_top10"] = ranked["in_top10_normalized"]
            else:
                row[f"{prefix}_crop_rank_norm"] = None
                row[f"{prefix}_crop_in_top10"] = False
            ver_res = ver_out.get(f"ver-{model}-{event_id}") or {}
            decision = decide_match(ver_res.get("parsed"), row["candidates"][: args.verify_top])
            row[f"{prefix}_verifier"] = verifier_outcome(decision, expected)
            row[f"{prefix}_ver_status"] = decision.get("status")
            row[f"{prefix}_ver_model"] = (decision.get("match") or {}).get("model")
            row[f"{prefix}_ver_reason"] = decision.get("reason")
            row[f"{prefix}_ver_error"] = ver_res.get("error")
            usage_blob[model] = {"crop": crop_res.get("usage"), "verifier": ver_res.get("usage")}
            row[f"{prefix}_ms"] = int(ver_res.get("elapsedMs") or 0) + int(crop_res.get("elapsedMs") or 0)
            row[f"{prefix}_api_model"] = ver_res.get("responseModel") or crop_res.get("responseModel") or model
        row["gpt41_usage"] = usage_blob[BASELINE_MODEL]
        row["gpt56_usage"] = usage_blob[CANDIDATE_MODEL]

    metrics = summarize(rows, probe)
    recommendation = recommend(metrics)
    fields = [
        "event_id",
        "stratum",
        "expected_raw",
        "in_pool",
        "prod_rank_norm",
        "prod_in_top10",
        "gpt41_crop_valid",
        "gpt41_crop_rank_norm",
        "gpt56_crop_valid",
        "gpt56_crop_rank_norm",
        "gpt41_verifier",
        "gpt56_verifier",
        "gpt41_ver_model",
        "gpt56_ver_model",
        "gpt41_ver_reason",
        "gpt56_ver_reason",
        "gpt41_api_model",
        "gpt56_api_model",
    ]
    with (out_dir / "per_image.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, default=str), encoding="utf-8")
    (out_dir / "recommendation.md").write_text(recommendation + "\n", encoding="utf-8")
    write_html(out_dir / "experiment_v4.html", rows, metrics, recommendation)
    slim = [{key: row.get(key) for key in row if key != "candidates"} for row in rows]
    (out_dir / "experiment_v4.json").write_text(
        json.dumps({"metrics": metrics, "recommendation": recommendation, "rows": slim}, indent=2, default=str),
        encoding="utf-8",
    )
    return {"metrics": metrics, "recommendation": recommendation}


def main(argv: list[str] | None = None) -> int:
    configure_logging()
    load_dotenv(REPO_ROOT / ".env")
    args = parse_args(argv)
    result = run(args)
    print(json.dumps({"metrics": result["metrics"], "recommendation": result["recommendation"]}, indent=2, default=str))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
