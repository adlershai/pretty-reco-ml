"""Issue #3 experiment v5: dual-path retrieval + GPT-4.1 verifier.

Usage:
    python -m evaluation.experiment_v5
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

from data.config import REPO_ROOT, load_dotenv
from embeddings.catalog_index import load_catalog_index
from embeddings.isolate import CropBox
from embeddings.match_image import decide_match
from embeddings.verifier import build_verifier_request, crop_jpeg_base64
from embeddings.vision_encoder import VisionEncoder
from embeddings.worker import configure_logging, decode_image
from evaluation.experiment_v2 import rank_payload, recall_block
from evaluation.experiment_v4 import (
    CRM_ROOT,
    fill_verifier_prompt,
    jpeg_base64,
    load_original,
    retry_failed_jobs,
    run_jobs,
    s3_keys_by_event,
)
from evaluation.image_match import catalog_image_url
from evaluation.retrieval_diagnostic import DEFAULT_MATCHES, DEFAULT_OUT, HISTORICAL_TOP, save_jpeg
from evaluation.v4_set import load_screenshot_rows, verifier_outcome
from evaluation.v5_merge import (
    GPT_TOP,
    MERGE_LIMIT,
    MERGE_POLICY,
    PROD_TOP,
    expected_in_hits,
    merge_retrieval_paths,
    merged_keys,
)

logger = logging.getLogger("experiment_v5")

OUT_DIR = DEFAULT_OUT / "experiment_v5"
V4_DIR = DEFAULT_OUT / "experiment_v4"
V3_CSV = DEFAULT_OUT / "experiment_v3" / "per_image.csv"
V3_ORIGINALS = DEFAULT_OUT / "experiment_v3" / "images" / "originals"
VERIFIER_MODEL = "gpt-4.1"
CROP_MODEL = "gpt-5.6"
V4_RECOVERIES = (721, 967, 1379, 1731)
V4_REGRESSIONS = (748, 975)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Issue #3 experiment v5 dual-path + GPT-4.1")
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    parser.add_argument("--v3-csv", type=Path, default=V3_CSV)
    parser.add_argument("--v4-dir", type=Path, default=V4_DIR)
    parser.add_argument("--originals", type=Path, default=V3_ORIGINALS)
    parser.add_argument("--matches", type=Path, default=DEFAULT_MATCHES)
    parser.add_argument("--skip-gpt", action="store_true")
    parser.add_argument("--reuse-gpt", action="store_true")
    parser.add_argument("--limit", type=int, default=0)
    return parser.parse_args(argv)


def screenshot_event_count(path: Path) -> int:
    from evaluation.v4_set import SCREENSHOT_STRATA

    rows = list(csv.DictReader(path.open(encoding="utf-8-sig", newline="")))
    return sum(
        1
        for row in rows
        if str(row.get("metrics_eligible") or "").lower() == "true"
        and str(row.get("stratum") or "") in SCREENSHOT_STRATA
    )


def full_box(image) -> CropBox:
    return CropBox(0, 0, image.size[0], image.size[1], "full")


def hits_payload(hits: list[Any]) -> list[dict[str, Any]]:
    rows = []
    for index, hit in enumerate(hits):
        rows.append(
            {
                "rank": index + 1,
                "model": hit.model,
                "score": float(hit.model_score),
                "best_image_type": hit.best_image_type,
                "model_id": hit.model_id,
            }
        )
    return rows


def load_v4_verifier(v4_dir: Path) -> dict[int, dict[str, Any]]:
    from evaluation.experiment_v4 import read_jsonl

    rows = read_jsonl(v4_dir / "verifier_results.jsonl")
    by_event: dict[int, dict[str, Any]] = {}
    for key, item in rows.items():
        if not key.startswith("ver-gpt-4.1-"):
            continue
        try:
            event_id = int(key.rsplit("-", 1)[-1])
        except ValueError:
            continue
        by_event[event_id] = item
    return by_event


def usage_tokens(blob: Any) -> tuple[int, int]:
    if not isinstance(blob, dict):
        return 0, 0
    inbound = blob.get("input_tokens") or blob.get("inputTokens") or 0
    outbound = blob.get("output_tokens") or blob.get("outputTokens") or 0
    return int(inbound or 0), int(outbound or 0)


def decide_choice(metrics: dict[str, Any]) -> tuple[str, list[str]]:
    a = metrics["arm_a"]
    b = metrics["arm_b"]
    focus = metrics["v4_focus"]
    reasons = [
        f"Unique screenshots n={metrics['n_unique']} (events {metrics['n_events']}). "
        f"Website {metrics['by_stratum']['website']}, social {metrics['by_stratum']['social']}.",
        f"Arm A (production Top-10 → GPT-4.1): correct={a['correct']} false_accept={a['false_accept']} "
        f"abstain={a['abstain']} in-pool={a['in_pool']} in-pool accuracy={a['in_pool_accuracy']}.",
        f"Arm B (dual-path merge≤{MERGE_LIMIT} → GPT-4.1): correct={b['correct']} false_accept={b['false_accept']} "
        f"abstain={b['abstain']} in-pool={b['in_pool']} in-pool accuracy={b['in_pool_accuracy']}.",
        f"Merged shortlist Recall@10-equivalent coverage (expected in merged): {b['merged_coverage']}. "
        f"Production coverage {a['in_pool']}/{metrics['n_unique']}; GPT-5.6-crop coverage {metrics['gpt56_coverage']}.",
        f"V4 recoveries {list(V4_RECOVERIES)} in merged={focus['recoveries_in_merged']}; "
        f"B outcomes={focus['recovery_outcomes']}.",
        f"V4 crop regressions {list(V4_REGRESSIONS)} still in production/merged={focus['regressions_in_merged']}; "
        f"B outcomes={focus['regression_outcomes']}.",
        f"False-accept events A={a['false_accept_events']} B={b['false_accept_events']}.",
        MERGE_POLICY,
    ]
    regressions_ok = all(item == "correct" for item in focus["regression_outcomes"].values())
    fa_up = b["false_accept"] > a["false_accept"]
    better = b["correct"] > a["correct"] and b["false_accept"] <= a["false_accept"]
    safer = b["false_accept"] < a["false_accept"] and b["correct"] >= a["correct"]
    if (better or safer) and regressions_ok and not fa_up:
        choice = "deploy dual-path behind a feature flag with rollback"
        reasons.append(
            "Arm B improves exact accepts without raising false accepts, and V4 crop-regression "
            "SKUs remain correct because production Top-10 is always in the merge."
        )
    else:
        choice = "retain existing pipeline"
        if fa_up:
            reasons.append("Arm B increases false accepts; averages would hide that. Do not deploy.")
        elif not better and not safer:
            reasons.append("Arm B does not improve correct accepts without added risk. Complexity is not justified.")
        if not regressions_ok:
            reasons.append("A V4 crop-regression SKU is no longer a correct MATCH on the dual path.")
    reasons.append(f"Choice: {choice}. No V6. Next step is implementation or closure after review.")
    return choice, reasons


def write_decision(path: Path, choice: str, reasons: list[str], metrics: dict[str, Any]) -> None:
    lines = [
        "# Experiment V5 decision",
        "",
        f"**Choice: {choice}.**",
        "",
        "This is the last offline screenshot experiment. No V6.",
        "",
        "## Why",
        "",
        *[f"- {line}" for line in reasons],
        "",
        "## Minimal implementation if deploying",
        "",
        "- Feature flag (default off) in pretty-reco-ml match path: run current isolate crop SigLIP Top-10 and GPT-5.6 crop SigLIP Top-10.",
        f"- Merge per documented policy (production first, GPT extras, cap {MERGE_LIMIT}). Keep GPT-4.1 `watiImageIdentity` unchanged.",
        "- Rollback = flag off → current production crop + Top-10 + GPT-4.1.",
        "- Do not switch the verifier model. Do not replace SigLIP.",
        "",
        "## If retaining",
        "",
        "- Leave production crop, Top-10, and GPT-4.1 verifier as they are.",
        "- Do not ship GPT-5.6 crop into ranking or the verifier pool.",
        "",
        f"Catalog snapshot reused from cache. Verifier model `{VERIFIER_MODEL}`. Crop model `{CROP_MODEL}` (API `gpt-5.6-sol` in V4).",
        "",
        "```json",
        json.dumps({k: metrics[k] for k in ("n_unique", "n_events", "arm_a", "arm_b", "v4_focus") if k in metrics}, indent=2),
        "```",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def write_html(path: Path, rows: list[dict[str, Any]], metrics: dict[str, Any], choice: str, reasons: list[str]) -> None:
    def img(src: str, caption: str) -> str:
        if not src:
            return ""
        return (
            f"<div><img src='{escape(src, quote=True)}' width='140' height='140' "
            "style='object-fit:contain;width:140px;height:140px;background:#eee;border:1px solid #ddd'/>"
            f"<div>{escape(caption)}</div></div>"
        )

    cards = []
    for row in rows:
        highlight = ""
        if row["event_id"] in V4_RECOVERIES:
            highlight = " background:#eef7ff"
        elif row["event_id"] in V4_REGRESSIONS:
            highlight = " background:#fff6e8"
        cards.append(
            f"<article style='border:1px solid #ddd;padding:10px;margin:0 0 16px 0;{highlight}'>"
            f"<h3>#{row['event_id']} {escape(str(row.get('stratum') or ''))} expected "
            f"{escape(str(row.get('expected_raw') or ''))}</h3>"
            "<div style='display:flex;gap:8px;flex-wrap:wrap'>"
            f"{img(row.get('original_rel') or '', 'original')}"
            f"{img(row.get('prod_crop_rel') or '', 'prod crop')}"
            f"{img(row.get('gpt56_crop_rel') or '', '5.6 crop')}"
            f"{img(row.get('expected_packshot') or '', 'expected')}"
            f"{img(row.get('a_packshot') or '', 'A ' + str(row.get('a_model') or 'UNCERTAIN'))}"
            f"{img(row.get('b_packshot') or '', 'B ' + str(row.get('b_model') or 'UNCERTAIN'))}"
            "</div>"
            "<p>"
            f"in prod@10={row.get('in_prod')} gpt56@10={row.get('in_gpt56')} merged={row.get('in_merged')} "
            f"merged_n={row.get('merged_n')} extras={row.get('merged_extras')} "
            f"A={escape(str(row.get('a_outcome') or ''))} ({escape(str(row.get('a_status') or ''))} "
            f"{escape(str(row.get('a_model') or ''))}) "
            f"B={escape(str(row.get('b_outcome') or ''))} ({escape(str(row.get('b_status') or ''))} "
            f"{escape(str(row.get('b_model') or ''))}) reused_A={row.get('b_reused_a')}"
            "</p></article>"
        )
    path.write_text(
        "<!doctype html><html><head><meta charset='utf-8'/><title>experiment v5</title></head>"
        "<body style='font-family:sans-serif;max-width:1200px;margin:24px'>"
        "<h1>Experiment V5 — dual-path retrieval + GPT-4.1 verifier</h1>"
        f"<p><strong>{escape(choice)}</strong></p>"
        f"<pre>{escape(chr(10).join(reasons))}</pre>"
        f"<pre>{escape(json.dumps(metrics, indent=2, default=str))}</pre>"
        + "".join(cards)
        + "</body></html>",
        encoding="utf-8",
    )


def summarize(rows: list[dict[str, Any]], n_events: int) -> dict[str, Any]:
    n = len(rows)

    def arm(prefix: str) -> dict[str, Any]:
        outcomes = [row[f"{prefix}_outcome"] for row in rows]
        fa_events = [row["event_id"] for row in rows if row[f"{prefix}_outcome"] == "false_accept"]
        in_pool_key = "in_prod" if prefix == "a" else "in_merged"
        pool = [row for row in rows if row.get(in_pool_key)]
        correct_pool = sum(1 for row in pool if row[f"{prefix}_outcome"] == "correct")
        return {
            "correct": outcomes.count("correct"),
            "false_accept": outcomes.count("false_accept"),
            "abstain": outcomes.count("abstain"),
            "in_pool": sum(1 for row in rows if row.get(in_pool_key)),
            "in_pool_accuracy": round(correct_pool / len(pool), 4) if pool else None,
            "false_accept_events": fa_events,
            "precision_accepted": round(
                outcomes.count("correct") / max(1, outcomes.count("correct") + outcomes.count("false_accept")),
                4,
            ),
        }

    a = arm("a")
    b = arm("b")
    b["merged_coverage"] = round(sum(1 for row in rows if row.get("in_merged")) / n, 4) if n else None
    focus = {
        "recoveries_in_merged": {
            event_id: next(row["in_merged"] for row in rows if row["event_id"] == event_id)
            for event_id in V4_RECOVERIES
            if any(row["event_id"] == event_id for row in rows)
        },
        "recovery_outcomes": {
            event_id: next(row["b_outcome"] for row in rows if row["event_id"] == event_id)
            for event_id in V4_RECOVERIES
            if any(row["event_id"] == event_id for row in rows)
        },
        "regressions_in_merged": {
            event_id: next(row["in_merged"] for row in rows if row["event_id"] == event_id)
            for event_id in V4_REGRESSIONS
            if any(row["event_id"] == event_id for row in rows)
        },
        "regression_outcomes": {
            event_id: next(row["b_outcome"] for row in rows if row["event_id"] == event_id)
            for event_id in V4_REGRESSIONS
            if any(row["event_id"] == event_id for row in rows)
        },
        "a_recovery_outcomes": {
            event_id: next(row["a_outcome"] for row in rows if row["event_id"] == event_id)
            for event_id in V4_RECOVERIES
            if any(row["event_id"] == event_id for row in rows)
        },
    }
    tokens_in = sum(usage_tokens(row.get("b_usage"))[0] for row in rows)
    tokens_out = sum(usage_tokens(row.get("b_usage"))[1] for row in rows)
    lat = [int(row["b_ms"]) for row in rows if row.get("b_ms")]
    return {
        "n_unique": n,
        "n_events": n_events,
        "by_stratum": {
            name: sum(1 for row in rows if row.get("stratum") == name)
            for name in ("website", "social", "screenshot_other")
        },
        "models": {
            "verifier": VERIFIER_MODEL,
            "crop": CROP_MODEL,
            "watiImageIdentity": "gpt-4.1",
            "merge_limit": MERGE_LIMIT,
            "merge_policy": MERGE_POLICY,
        },
        "gpt56_coverage": sum(1 for row in rows if row.get("in_gpt56")),
        "arm_a": a,
        "arm_b": b,
        "v4_focus": focus,
        "recall_prod": recall_block(rows, "prod_rank_norm"),
        "recall_gpt56": recall_block(rows, "gpt56_rank_norm"),
        "usage_arm_b": {
            "input_tokens": tokens_in,
            "output_tokens": tokens_out,
            "calls": sum(1 for row in rows if row.get("b_usage")),
            "approx_usd": round(tokens_in / 1_000_000 * 2.0 + tokens_out / 1_000_000 * 8.0, 3),
        },
        "latency_ms_arm_b": {
            "n": len(lat),
            "mean": round(sum(lat) / len(lat), 1) if lat else None,
            "min": min(lat) if lat else None,
            "max": max(lat) if lat else None,
        },
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    out_dir: Path = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    screens = load_screenshot_rows(args.v3_csv)
    if args.limit:
        screens = screens[: int(args.limit)]
    n_events = screenshot_event_count(args.v3_csv)
    s3_map = s3_keys_by_event(args.matches)
    catalog = load_catalog_index()
    encoder = VisionEncoder()
    session = requests.Session()
    packshot_cache: dict[str, str] = {}
    v4_ver = load_v4_verifier(args.v4_dir)
    rows: list[dict[str, Any]] = []
    jobs: list[dict[str, Any]] = []

    for item in screens:
        event_id = int(item["event_id"])
        expected = item.get("expected_raw")
        original = load_original(event_id, args.originals, session, s3_map.get(event_id))
        prod_path = args.v4_dir / "images" / "production_crops" / f"{event_id}.jpg"
        gpt_path = args.v4_dir / "images" / "gpt56_crops" / f"{event_id}.jpg"
        prod_crop = decode_image(prod_path.read_bytes()) if prod_path.is_file() else original
        gpt_crop = decode_image(gpt_path.read_bytes()) if gpt_path.is_file() else None
        save_jpeg(original, out_dir / "images" / "originals" / f"{event_id}.jpg")
        save_jpeg(prod_crop, out_dir / "images" / "production_crops" / f"{event_id}.jpg")
        if gpt_crop is not None:
            save_jpeg(gpt_crop, out_dir / "images" / "gpt56_crops" / f"{event_id}.jpg")

        prod_hits = catalog.search_models(encoder.encode(prod_crop), top=50)
        gpt_hits = catalog.search_models(encoder.encode(gpt_crop), top=50) if gpt_crop is not None else []
        merged = merge_retrieval_paths(prod_hits, gpt_hits, prod_top=PROD_TOP, gpt_top=GPT_TOP, limit=MERGE_LIMIT)
        prod_rank = rank_payload(prod_hits, expected)
        gpt_rank = rank_payload(gpt_hits, expected) if gpt_hits else {
            "expected_rank_normalized": None,
            "in_top10_normalized": False,
        }
        in_prod = expected_in_hits(prod_hits, expected, top=HISTORICAL_TOP)
        in_gpt = expected_in_hits(gpt_hits, expected, top=HISTORICAL_TOP)
        in_merged = expected_in_hits(merged, expected)
        print(
            f"event {event_id} prod@10={in_prod} gpt56@10={in_gpt} merged={in_merged} n={len(merged)}",
            flush=True,
        )
        prod_keys = merged_keys(merge_retrieval_paths(prod_hits, [], prod_top=PROD_TOP, gpt_top=0, limit=PROD_TOP))
        same_pool = prod_keys == merged_keys(merged)
        a_raw = v4_ver.get(event_id) or {}
        a_decision = decide_match(a_raw.get("parsed"), hits_payload(prod_hits)[:PROD_TOP])
        a_outcome = verifier_outcome(a_decision, expected)
        row = {
            "event_id": event_id,
            "stratum": item.get("stratum"),
            "expected_raw": expected,
            "expected_normalized": item.get("expected_normalized"),
            "image_sha256": item.get("image_sha256"),
            "in_prod": in_prod,
            "in_gpt56": in_gpt,
            "in_merged": in_merged,
            "prod_rank_norm": prod_rank["expected_rank_normalized"],
            "gpt56_rank_norm": gpt_rank["expected_rank_normalized"],
            "merged_n": len(merged),
            "merged_extras": sum(1 for entry in merged if entry["paths"] == ["gpt56"]),
            "merged_models": ",".join(entry["model"] for entry in merged),
            "same_pool_as_prod": same_pool,
            "original_rel": f"images/originals/{event_id}.jpg",
            "prod_crop_rel": f"images/production_crops/{event_id}.jpg",
            "gpt56_crop_rel": f"images/gpt56_crops/{event_id}.jpg" if gpt_crop is not None else "",
            "expected_packshot": catalog_image_url(expected, "main") if expected else "",
            "a_status": a_decision.get("status"),
            "a_model": (a_decision.get("match") or {}).get("model"),
            "a_reason": a_decision.get("reason"),
            "a_outcome": a_outcome,
            "a_packshot": catalog_image_url(a_decision.get("match")["model"], "main")
            if a_decision.get("match")
            else "",
            "candidates_prod": hits_payload(prod_hits)[:PROD_TOP],
            "candidates_gpt56": hits_payload(gpt_hits)[:GPT_TOP],
            "candidates_merged": merged,
            "crop_b64": jpeg_base64(prod_crop),
        }
        rows.append(row)
        if same_pool:
            row["b_reused_a"] = True
            continue
        row["b_reused_a"] = False
        verifier = build_verifier_request(merged, catalog_rows=list(catalog.rows), verify_top=len(merged))
        filled = fill_verifier_prompt(verifier, crop_jpeg_base64(prod_crop, full_box(prod_crop)), session, packshot_cache)
        jobs.append(
            {
                "id": f"ver-dual-gpt-4.1-{event_id}",
                "model": VERIFIER_MODEL,
                "jsonSchema": verifier["jsonSchema"],
                "prompt": filled,
            }
        )

    jobs_path = out_dir / "verifier_jobs.jsonl"
    results_path = out_dir / "verifier_results.jsonl"
    if args.skip_gpt:
        from evaluation.experiment_v4 import read_jsonl

        ver_out = read_jsonl(results_path)
    elif args.reuse_gpt:
        ver_out = retry_failed_jobs(jobs_path, results_path)
        missing = [job for job in jobs if job["id"] not in ver_out]
        if missing:
            from evaluation.experiment_v4 import read_jsonl

            fresh = run_jobs(missing, out_dir / "verifier_jobs_missing.jsonl", out_dir / "verifier_results_missing.jsonl")
            ver_out.update(fresh)
            from evaluation.experiment_v4 import merge_jsonl

            merge_jsonl(results_path, ver_out)
    else:
        ver_out = run_jobs(jobs, jobs_path, results_path)
        ver_out = retry_failed_jobs(jobs_path, results_path)

    for row in rows:
        event_id = int(row["event_id"])
        expected = row["expected_raw"]
        if row.get("b_reused_a"):
            row["b_status"] = row["a_status"]
            row["b_model"] = row["a_model"]
            row["b_reason"] = row["a_reason"]
            row["b_outcome"] = row["a_outcome"]
            row["b_packshot"] = row["a_packshot"]
            row["b_usage"] = None
            row["b_ms"] = 0
            row["b_error"] = None
            continue
        ver = ver_out.get(f"ver-dual-gpt-4.1-{event_id}") or {}
        decision = decide_match(ver.get("parsed"), row["candidates_merged"])
        row["b_status"] = decision.get("status")
        row["b_model"] = (decision.get("match") or {}).get("model")
        row["b_reason"] = decision.get("reason")
        row["b_outcome"] = verifier_outcome(decision, expected)
        row["b_packshot"] = catalog_image_url(row["b_model"], "main") if row["b_model"] else ""
        row["b_usage"] = ver.get("usage")
        row["b_ms"] = int(ver.get("elapsedMs") or 0)
        row["b_error"] = ver.get("error")
        print(f"scored {event_id} A={row['a_outcome']} B={row['b_outcome']}", flush=True)

    metrics = summarize(rows, n_events)
    choice, reasons = decide_choice(metrics)
    metrics["choice"] = choice
    fields = [
        "event_id",
        "stratum",
        "expected_raw",
        "in_prod",
        "in_gpt56",
        "in_merged",
        "prod_rank_norm",
        "gpt56_rank_norm",
        "merged_n",
        "merged_extras",
        "same_pool_as_prod",
        "a_outcome",
        "a_status",
        "a_model",
        "b_outcome",
        "b_status",
        "b_model",
        "b_reused_a",
        "b_error",
        "merged_models",
        "a_reason",
        "b_reason",
    ]
    with (out_dir / "per_image.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, default=str), encoding="utf-8")
    write_decision(out_dir / "decision.md", choice, reasons, metrics)
    write_html(out_dir / "report.html", rows, metrics, choice, reasons)
    slim = [{key: row.get(key) for key in row if key not in {"crop_b64", "candidates_prod", "candidates_gpt56"}} for row in rows]
    (out_dir / "experiment_v5.json").write_text(
        json.dumps({"metrics": metrics, "choice": choice, "reasons": reasons, "rows": slim}, indent=2, default=str),
        encoding="utf-8",
    )
    return {"metrics": metrics, "choice": choice, "reasons": reasons}


def main(argv: list[str] | None = None) -> int:
    configure_logging()
    load_dotenv(REPO_ROOT / ".env")
    args = parse_args(argv)
    result = run(args)
    print(json.dumps({"choice": result["choice"], "metrics": result["metrics"], "reasons": result["reasons"]}, indent=2, default=str))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
