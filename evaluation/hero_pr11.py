"""PR #11 paired A/B: baseline isolate vs MATCH_HERO_CROP. Read-only.

Usage:
    .venv/Scripts/python.exe -m evaluation.hero_pr11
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
from embeddings.isolate import clear_hero_crop, crop_image, propose_crops
from embeddings.match_image import decide_match, match_image, match_result_to_dict
from embeddings.verifier import JSON_SCHEMA, crop_jpeg_base64
from embeddings.vision_encoder import VisionEncoder
from embeddings.worker import configure_logging
from evaluation.experiment_v2 import rank_payload, recall_block
from evaluation.experiment_v4 import (
    fill_verifier_prompt,
    load_original,
    retry_failed_jobs,
    run_jobs,
    s3_keys_by_event,
    usage_tokens,
)
from evaluation.image_match import catalog_image_url
from evaluation.retrieval_diagnostic import DEFAULT_MATCHES, DEFAULT_OUT, HISTORICAL_TOP, save_jpeg
from evaluation.v4_set import load_screenshot_rows, verifier_outcome

logger = logging.getLogger("hero_pr11")

OUT_DIR = DEFAULT_OUT / "hero_pr11"
V3_CSV = DEFAULT_OUT / "experiment_v3" / "per_image.csv"
V3_ORIGINALS = DEFAULT_OUT / "experiment_v3" / "images" / "originals"
VERIFIER_MODEL = "gpt-4.1"
FOCUS_EVENTS = (967, 1041, 1068, 1070, 1071, 1072)
SUCCESS_EVENTS = (1068, 1070, 1071, 1072)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="PR #11 hero-crop paired A/B")
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    parser.add_argument("--v3-csv", type=Path, default=V3_CSV)
    parser.add_argument("--originals", type=Path, default=V3_ORIGINALS)
    parser.add_argument("--matches", type=Path, default=DEFAULT_MATCHES)
    parser.add_argument("--verify-top", type=int, default=10)
    parser.add_argument("--skip-gpt", action="store_true")
    parser.add_argument("--reuse-gpt", action="store_true")
    parser.add_argument("--limit", type=int, default=0)
    return parser.parse_args(argv)


def _box_payload(box: Any) -> dict[str, Any]:
    return {"reason": box.reason, "box": box.as_list()}


def _arm_match(image, encoder, catalog, *, include_hero: bool, verify_top: int) -> dict[str, Any]:
    proposed = propose_crops(image, include_hero=include_hero)
    hero = clear_hero_crop(image) if include_hero else None
    result = match_image(image, encoder, catalog, top=10, include_hero=include_hero)
    payload = match_result_to_dict(
        result,
        image_size=image.size,
        image=image,
        catalog=catalog,
        verify_top=verify_top,
    )
    ranked = rank_payload(result.candidates, None)
    return {
        "result": result,
        "payload": payload,
        "proposed": [_box_payload(box) for box in proposed],
        "hero_box": _box_payload(hero) if hero is not None else None,
        "selected": _box_payload(result.crop),
        "hero_used": bool(include_hero and result.crop.reason.startswith("hero_")),
        "image_kind": result.image_kind,
        "candidates": payload.get("candidates") or [],
        "ranked": ranked,
        "crop_b64": payload["preprocessing"].get("crop_jpeg_base64") or crop_jpeg_base64(image, result.crop),
        "verifier": payload.get("verifier"),
    }


def _fill_ranks(arm: dict[str, Any], expected: str | None) -> None:
    ranked = rank_payload(arm["result"].candidates, expected)
    arm["ranked"] = ranked
    arm["rank_norm"] = ranked["expected_rank_normalized"]
    arm["in_top10"] = ranked["in_top10_normalized"]
    arm["top1"] = ranked["top1"]
    arm["top10"] = ",".join(hit.model for hit in arm["result"].candidates[:HISTORICAL_TOP])


def arm_metrics(rows: list[dict[str, Any]], prefix: str) -> dict[str, Any]:
    n = len(rows)
    correct = sum(1 for row in rows if row.get(f"{prefix}_ver_outcome") == "correct")
    false_accept = sum(1 for row in rows if row.get(f"{prefix}_ver_outcome") == "false_accept")
    abstain = sum(1 for row in rows if row.get(f"{prefix}_ver_outcome") == "abstain")
    accepted = correct + false_accept
    recall = recall_block(
        [
            {**row, "rank": row.get(f"{prefix}_rank_norm")}
            for row in rows
        ],
        "rank",
    )
    return {
        "n": n,
        **{key: recall[key] for key in recall if key != "n"},
        "correct_accepted": correct,
        "false_accepted": false_accept,
        "abstained": abstain,
        "accepted": accepted,
        "precision": round(correct / accepted, 4) if accepted else None,
        "coverage": round(correct / n, 4) if n else None,
        "hero_used": sum(1 for row in rows if row.get(f"{prefix}_hero_used") is True),
    }


def decide(metrics: dict[str, Any]) -> str:
    overall = metrics["overall"]
    a = overall["A"]
    b = overall["B"]
    lines = [
        f"Cohort: {metrics['n_unique']} unique confirmed screenshots "
        f"({metrics['n_events']} events). Website {metrics['n_website']}, "
        f"social {metrics['n_social']}. Same catalog, same gpt-4.1 verifier.",
        f"Retrieval Top-10: A hits={a.get('hits@10')} R@10={a.get('recall@10')}; "
        f"B hits={b.get('hits@10')} R@10={b.get('recall@10')}.",
        f"Identity: A correct={a['correct_accepted']} false_accept={a['false_accepted']} "
        f"abstain={a['abstained']} precision={a['precision']} coverage={a['coverage']}.",
        f"Identity: B correct={b['correct_accepted']} false_accept={b['false_accepted']} "
        f"abstain={b['abstained']} precision={b['precision']} coverage={b['coverage']}.",
        f"Hero crop actually selected (not only proposed): {b['hero_used']}/{b['n']}.",
        f"Gains Top-10 {metrics['gains_top10']}; regressions Top-10 {metrics['regressions_top10']}.",
        f"New false accepts vs A: {metrics['new_false_accepts']}.",
        "n=22 is a small paired sample; treat deltas as directional.",
    ]
    new_fa = metrics["new_false_accepts"]
    recall_gain = int(b.get("hits@10") or 0) - int(a.get("hits@10") or 0)
    correct_gain = int(b["correct_accepted"]) - int(a["correct_accepted"])
    if new_fa:
        choice = "keep disabled"
        lines.append(
            f"Decision: **keep disabled**. New false accepted SKUs {new_fa} "
            "block enabling MATCH_HERO_CROP."
        )
    elif correct_gain > 0 and int(b["false_accepted"]) <= int(a["false_accepted"]) and not metrics["regressions_top10"]:
        choice = "enable"
        lines.append(
            "Decision: **enable** behind MATCH_HERO_CROP=1 with rollback by unsetting the flag. "
            f"Correct accepts +{correct_gain}, Top-10 +{recall_gain}, no new false accepts."
        )
    elif recall_gain > 0 and not metrics["regressions_top10"] and int(b["false_accepted"]) <= int(a["false_accepted"]):
        choice = "keep disabled"
        lines.append(
            "Decision: **keep disabled**. Retrieval improved but end-to-end accepted "
            "matches did not improve enough to change production."
        )
    else:
        choice = "keep disabled"
        lines.append("Decision: **keep disabled**. Evidence of benefit is insufficient.")
    lines.append(f"Gate: {choice}. Do not merge as an enabled default. No V6.")
    if choice == "enable":
        lines.append(
            "Activation: set MATCH_HERO_CROP=1 in Adler pretty-reco-ml `.env` and restart "
            "`pretty-reco-ml.service`. Rollback: remove the var or set 0 and restart."
        )
    return "\n".join(lines)


def write_html(path: Path, rows: list[dict[str, Any]], metrics: dict[str, Any], decision: str) -> None:
    cards = []
    for row in rows:
        changed = row.get("changed")
        border = "#c00" if changed else "#ddd"
        cards.append(
            f"<article style='border:1px solid {border};padding:10px;margin:0 0 16px 0'>"
            f"<h3>#{row['event_ids']} {escape(str(row.get('stratum') or ''))} "
            f"expected {escape(str(row.get('expected_raw') or ''))}"
            f"{' CHANGED' if changed else ''}</h3>"
            "<div style='display:flex;gap:8px;flex-wrap:wrap'>"
            f"<div><img src='{escape(str(row.get('original_rel') or ''), quote=True)}' width='140' height='140' "
            "style='object-fit:contain;width:140px;height:140px;background:#eee'/><div>original</div></div>"
            f"<div><img src='{escape(str(row.get('a_crop_rel') or ''), quote=True)}' width='140' height='140' "
            "style='object-fit:contain;width:140px;height:140px;background:#eee'/><div>A {escape(str(row.get('a_reason') or ''))}</div></div>"
            f"<div><img src='{escape(str(row.get('b_crop_rel') or ''), quote=True)}' width='140' height='140' "
            "style='object-fit:contain;width:140px;height:140px;background:#eee'/><div>B {escape(str(row.get('b_reason') or ''))}</div></div>"
            f"<div><img src='{escape(str(row.get('expected_packshot') or ''), quote=True)}' width='140' height='140' "
            "style='object-fit:contain;width:140px;height:140px;background:#eee'/><div>expected</div></div>"
            "</div>"
            "<p>"
            f"A rank={row.get('a_rank_norm')} top10={row.get('a_in_top10')} "
            f"ver={escape(str(row.get('a_ver_outcome') or ''))} "
            f"{escape(str(row.get('a_ver_model') or ''))}<br/>"
            f"B rank={row.get('b_rank_norm')} top10={row.get('b_in_top10')} hero_used={row.get('b_hero_used')} "
            f"ver={escape(str(row.get('b_ver_outcome') or ''))} "
            f"{escape(str(row.get('b_ver_model') or ''))}<br/>"
            f"A Top10 {escape(str(row.get('a_top10') or ''))}<br/>"
            f"B Top10 {escape(str(row.get('b_top10') or ''))}"
            "</p></article>"
        )
    path.write_text(
        "<!doctype html><html><head><meta charset='utf-8'/><title>PR11 hero crop A/B</title></head>"
        "<body style='font-family:sans-serif;max-width:1200px;margin:24px'>"
        "<h1>PR #11 — baseline vs MATCH_HERO_CROP</h1>"
        f"<pre>{escape(decision)}</pre>"
        f"<pre>{escape(json.dumps(metrics, indent=2, default=str))}</pre>"
        + "".join(cards)
        + "</body></html>",
        encoding="utf-8",
    )


def run(args: argparse.Namespace) -> dict[str, Any]:
    if not args.v3_csv.is_file():
        raise FileNotFoundError(f"missing V3 screenshot labels: {args.v3_csv}")
    screens = load_screenshot_rows(args.v3_csv)
    if args.limit:
        screens = screens[: int(args.limit)]
    s3_map = s3_keys_by_event(args.matches)
    catalog = load_catalog_index()
    encoder = VisionEncoder()
    session = requests.Session()
    packshot_cache: dict[str, str] = {}
    out_dir: Path = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    verifier_jobs: list[dict[str, Any]] = []
    originals: dict[str, Any] = {}

    for item in screens:
        event_id = int(item["event_id"])
        image = load_original(event_id, args.originals, session, s3_map.get(event_id))
        originals[event_id] = image
        save_jpeg(image, out_dir / "images" / "originals" / f"{event_id}.jpg")
        expected = item.get("expected_raw")
        arm_a = _arm_match(image, encoder, catalog, include_hero=False, verify_top=int(args.verify_top))
        arm_b = _arm_match(image, encoder, catalog, include_hero=True, verify_top=int(args.verify_top))
        _fill_ranks(arm_a, expected)
        _fill_ranks(arm_b, expected)
        save_jpeg(crop_image(image, arm_a["result"].crop), out_dir / "images" / "a_crops" / f"{event_id}.jpg")
        save_jpeg(crop_image(image, arm_b["result"].crop), out_dir / "images" / "b_crops" / f"{event_id}.jpg")
        row = {
            "event_id": event_id,
            "event_ids": str(event_id),
            "image_sha256": item.get("image_sha256"),
            "stratum": item.get("stratum"),
            "in_original_22": True,
            "expected_raw": expected,
            "expected_normalized": item.get("expected_normalized"),
            "original_rel": f"images/originals/{event_id}.jpg",
            "expected_packshot": catalog_image_url(expected, "main") if expected else "",
            "a_proposed": json.dumps(arm_a["proposed"]),
            "b_proposed": json.dumps(arm_b["proposed"]),
            "a_reason": arm_a["result"].crop.reason,
            "b_reason": arm_b["result"].crop.reason,
            "a_crop": json.dumps(arm_a["result"].crop.as_list()),
            "b_crop": json.dumps(arm_b["result"].crop.as_list()),
            "a_crop_rel": f"images/a_crops/{event_id}.jpg",
            "b_crop_rel": f"images/b_crops/{event_id}.jpg",
            "a_hero_used": False,
            "b_hero_used": arm_b["hero_used"],
            "b_hero_box": json.dumps(arm_b["hero_box"]),
            "a_kind": arm_a["image_kind"],
            "b_kind": arm_b["image_kind"],
            "a_rank_norm": arm_a["rank_norm"],
            "b_rank_norm": arm_b["rank_norm"],
            "a_in_top10": arm_a["in_top10"],
            "b_in_top10": arm_b["in_top10"],
            "a_top1": arm_a["top1"],
            "b_top1": arm_b["top1"],
            "a_top10": arm_a["top10"],
            "b_top10": arm_b["top10"],
            "a_candidates": arm_a["candidates"],
            "b_candidates": arm_b["candidates"],
            "a_verifier": arm_a["verifier"],
            "b_verifier": arm_b["verifier"],
            "a_crop_b64": arm_a["crop_b64"],
            "b_crop_b64": arm_b["crop_b64"],
        }
        rows.append(row)
        for prefix, arm in (("a", arm_a), ("b", arm_b)):
            verifier = arm["verifier"]
            crop_b64 = arm["crop_b64"]
            if verifier and crop_b64 and not args.skip_gpt and not args.reuse_gpt:
                filled = fill_verifier_prompt(verifier, crop_b64, session, packshot_cache)
                verifier_jobs.append(
                    {
                        "id": f"ver-{prefix}-{event_id}",
                        "model": VERIFIER_MODEL,
                        "jsonSchema": JSON_SCHEMA,
                        "prompt": filled,
                    }
                )
        print(
            f"matched {event_id} A={arm_a['result'].crop.reason}/{arm_a['in_top10']} "
            f"B={arm_b['result'].crop.reason}/{arm_b['in_top10']} hero_used={arm_b['hero_used']}",
            flush=True,
        )

    ver_path = out_dir / "verifier_results.jsonl"
    if args.skip_gpt:
        ver_out = {}
    elif args.reuse_gpt:
        ver_out = retry_failed_jobs(out_dir / "verifier_jobs.jsonl", ver_path)
    else:
        ver_out = run_jobs(verifier_jobs, out_dir / "verifier_jobs.jsonl", ver_path)
        ver_out = retry_failed_jobs(out_dir / "verifier_jobs.jsonl", ver_path)

    for row in rows:
        event_id = int(row["event_id"])
        expected = row["expected_raw"]
        for prefix, candidates in (("a", row["a_candidates"]), ("b", row["b_candidates"])):
            ver_res = ver_out.get(f"ver-{prefix}-{event_id}") or {}
            if args.skip_gpt:
                row[f"{prefix}_ver_outcome"] = "skipped"
                row[f"{prefix}_ver_status"] = ""
                row[f"{prefix}_ver_model"] = ""
                row[f"{prefix}_ver_reason"] = ""
                row[f"{prefix}_ver_ms"] = 0
                row[f"{prefix}_ver_tokens_in"] = 0
                row[f"{prefix}_ver_tokens_out"] = 0
                continue
            decision = decide_match(ver_res.get("parsed"), candidates[: args.verify_top])
            row[f"{prefix}_ver_outcome"] = verifier_outcome(decision, expected)
            row[f"{prefix}_ver_status"] = decision.get("status")
            row[f"{prefix}_ver_model"] = (decision.get("match") or {}).get("model")
            row[f"{prefix}_ver_reason"] = decision.get("reason")
            row[f"{prefix}_ver_error"] = ver_res.get("error")
            row[f"{prefix}_ver_ms"] = int(ver_res.get("elapsedMs") or 0)
            inbound, outbound = usage_tokens(ver_res.get("usage"))
            row[f"{prefix}_ver_tokens_in"] = inbound
            row[f"{prefix}_ver_tokens_out"] = outbound
            row[f"{prefix}_api_model"] = ver_res.get("responseModel") or VERIFIER_MODEL
        row["changed"] = (
            row.get("a_in_top10") != row.get("b_in_top10")
            or row.get("a_ver_outcome") != row.get("b_ver_outcome")
            or row.get("a_reason") != row.get("b_reason")
        )

    website = [row for row in rows if row.get("stratum") == "website"]
    social = [row for row in rows if row.get("stratum") == "social"]
    gains = [int(row["event_id"]) for row in rows if not row["a_in_top10"] and row["b_in_top10"]]
    lost = [int(row["event_id"]) for row in rows if row["a_in_top10"] and not row["b_in_top10"]]
    new_fa = [
        int(row["event_id"])
        for row in rows
        if row.get("a_ver_outcome") != "false_accept" and row.get("b_ver_outcome") == "false_accept"
    ]
    metrics = {
        "n_unique": len(rows),
        "n_events": len(rows),
        "n_website": len(website),
        "n_social": len(social),
        "original_22_reported_separately": True,
        "focus_events_present": {
            event_id: any(int(row["event_id"]) == event_id for row in rows)
            for event_id in FOCUS_EVENTS
        },
        "success_events": {
            str(event_id): next((row for row in rows if int(row["event_id"]) == event_id), None)
            and {
                "a_top10": next(row["a_in_top10"] for row in rows if int(row["event_id"]) == event_id),
                "b_top10": next(row["b_in_top10"] for row in rows if int(row["event_id"]) == event_id),
                "a_ver": next(row.get("a_ver_outcome") for row in rows if int(row["event_id"]) == event_id),
                "b_ver": next(row.get("b_ver_outcome") for row in rows if int(row["event_id"]) == event_id),
            }
            for event_id in SUCCESS_EVENTS
            if any(int(row["event_id"]) == event_id for row in rows)
        },
        "overall": {"A": arm_metrics(rows, "a"), "B": arm_metrics(rows, "b")},
        "website": {"A": arm_metrics(website, "a"), "B": arm_metrics(website, "b")},
        "social": {"A": arm_metrics(social, "a"), "B": arm_metrics(social, "b")},
        "gains_top10": gains,
        "regressions_top10": lost,
        "new_false_accepts": new_fa,
        "verifier_model": VERIFIER_MODEL,
        "catalog_images": len(catalog.rows),
    }
    text = decide(metrics)
    fields = [
        "event_id",
        "image_sha256",
        "stratum",
        "in_original_22",
        "expected_raw",
        "expected_normalized",
        "a_reason",
        "b_reason",
        "a_crop",
        "b_crop",
        "b_hero_used",
        "b_hero_box",
        "a_kind",
        "b_kind",
        "a_rank_norm",
        "b_rank_norm",
        "a_in_top10",
        "b_in_top10",
        "a_top1",
        "b_top1",
        "a_top10",
        "b_top10",
        "a_ver_outcome",
        "b_ver_outcome",
        "a_ver_status",
        "b_ver_status",
        "a_ver_model",
        "b_ver_model",
        "a_ver_ms",
        "b_ver_ms",
        "a_ver_tokens_in",
        "b_ver_tokens_in",
        "a_api_model",
        "b_api_model",
        "changed",
    ]
    with (out_dir / "per_image.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, default=str), encoding="utf-8")
    (out_dir / "decision.md").write_text(text + "\n", encoding="utf-8")
    write_html(out_dir / "report.html", rows, metrics, text)
    return {"metrics": metrics, "decision": text}


def main(argv: list[str] | None = None) -> int:
    configure_logging()
    load_dotenv(REPO_ROOT / ".env")
    args = parse_args(argv)
    result = run(args)
    print(result["decision"])
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
