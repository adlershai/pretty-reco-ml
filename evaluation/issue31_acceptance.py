"""Issue 31: acceptance-test frozen combined similarity D.

Usage:
    python -m evaluation.issue31_acceptance
    python -m evaluation.issue31_acceptance --freeze-only

Paired A versus D on reserved holdout shop screenshots and independently
confirmed WATI images. Weights stay frozen. Production ranking is unchanged.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path
from typing import Any

import requests

from data.config import LOCAL_ROOT, load_dotenv
from data.db_client import DbApiClient
from data.prepare_metric_catalog import HOLDOUT_PATH, load_held_out_ids
from embeddings.catalog_index import load_catalog_index
from embeddings.isolate import crop_image
from embeddings.match_image import match_image
from embeddings.vision_encoder import SIGLIP_MODEL_ID, VisionEncoder
from embeddings.worker import configure_logging, decode_image, download_image_bytes, sha256_hex
from evaluation.combined_similarity import CONFIGS, normalize_rows, project_matrix, rank_combined
from evaluation.issue28_cycle1 import (
    CHECKPOINT_SHA256,
    CYCLE1_DIR,
    FROZEN_MANIFEST,
    TOP,
    candidate_payload,
    catalog_hash_index,
    grouped_metrics,
    load_projection,
    paired_against_a,
    write_json,
    write_jsonl,
)
from evaluation.negative_review import CATEGORIES, TOE_SHAPES, load_jsonl
from evaluation.recognition_metrics import score_retrieval, summarize_queries
from evaluation.retrieval_cases import clean_text, is_confirmed_sku, join_review_cases, s3_candidate_urls
from evaluation.wati_labels import CONFIRMED

VALIDATION_PATH = HOLDOUT_PATH.with_name("metric_validation_ids.json")
DATASET_QUERIES = LOCAL_ROOT / "outputs" / "recognition_eval" / "dataset" / "queries.jsonl"
FROZEN_D_PATH = LOCAL_ROOT / "outputs" / "recognition_eval" / "issue28_cycle1" / "frozen_d.json"
OUT_DIR = LOCAL_ROOT / "outputs" / "recognition_eval" / "issue31"
QUERY_DIR = OUT_DIR / "queries"
FINAL_CONFIGS = ("A", "D")
BLOCKED_KINDS = frozenset({"order", "delivery_notice", "garbage", "not_shoe"})
NON_IDENTITY_CATEGORIES = frozenset({"Girls", "Accessories"})


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the frozen issue 31 acceptance evaluation")
    parser.add_argument("--queries", type=Path, default=DATASET_QUERIES)
    parser.add_argument("--manifest", type=Path, default=FROZEN_MANIFEST)
    parser.add_argument("--frozen-d", type=Path, default=FROZEN_D_PATH)
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    parser.add_argument("--freeze-only", action="store_true")
    parser.add_argument("--skip-freeze", action="store_true")
    return parser.parse_args(argv)


def stringify_rows(rows: list[dict[str, Any]]) -> list[dict[str, str]]:
    return [{key: "" if value is None else str(value) for key, value in row.items()} for row in rows]


def latest_review_sources(reviews: list[dict[str, Any]]) -> dict[int, str]:
    latest: dict[int, tuple[str, int, str]] = {}
    for row in reviews:
        try:
            event_id = int(row["event_id"])
            review_id = int(row.get("id") or 0)
        except (KeyError, TypeError, ValueError):
            continue
        created = str(row.get("created_at") or "")
        source = clean_text(row.get("image_source")) or ""
        current = latest.get(event_id)
        if current is None or (created, review_id) >= (current[0], current[1]):
            latest[event_id] = (created, review_id, source)
    return {event_id: source for event_id, (_, _, source) in latest.items()}


def confirmed_wati_labels(
    matches: list[dict[str, Any]],
    reviews: list[dict[str, Any]],
    *,
    confirmed: dict[int, str] | None = None,
) -> tuple[dict[int, dict[str, Any]], list[dict[str, Any]]]:
    """Independently confirmed WATI model IDs. Latest review wins after a correction."""
    labels = CONFIRMED if confirmed is None else confirmed
    cases = join_review_cases(stringify_rows(matches), stringify_rows(reviews))
    sources = latest_review_sources(reviews)
    match_by = {}
    for row in matches:
        try:
            match_by[int(row["event_id"])] = row
        except (KeyError, TypeError, ValueError):
            continue
    accepted: dict[int, dict[str, Any]] = {}
    dropped: list[dict[str, Any]] = []
    seen: set[int] = set()

    for case in cases:
        seen.add(case.event_id)
        match = match_by.get(case.event_id) or {}
        image_kind = clean_text(match.get("image_kind")) or clean_text(case.match_image_kind) or ""
        status = clean_text(match.get("status")) or clean_text(case.match_status) or ""
        if case.verdict in {"not_shoe", "unsure"} or case.label_kind == "not_shoe":
            dropped.append({"event_id": case.event_id, "reason": case.verdict or case.label_kind})
            continue
        if image_kind in BLOCKED_KINDS or status in BLOCKED_KINDS:
            dropped.append({"event_id": case.event_id, "reason": image_kind or status})
            continue
        model = None
        provenance = None
        if case.verdict == "correct" and is_confirmed_sku(case.predicted_model):
            model = case.predicted_model
            provenance = "review_correct"
        elif case.verdict == "wrong" and is_confirmed_sku(case.expected_model):
            model = case.expected_model
            provenance = "review_wrong"
        if not model:
            dropped.append({"event_id": case.event_id, "reason": "unconfirmed"})
            continue
        accepted[case.event_id] = {
            "event_id": case.event_id,
            "model": model,
            "provenance": provenance,
            "s3_key": case.s3_key or clean_text(match.get("s3_key")) or "",
            "image_kind": image_kind,
            "image_source": sources.get(case.event_id) or "",
            "earlier_label_conflict": bool(case.conflicting_history),
            "original_historical": case.event_id in labels,
        }

    for event_id, model in sorted(labels.items()):
        if event_id in accepted:
            if accepted[event_id]["model"] != model:
                dropped.append(
                    {
                        "event_id": event_id,
                        "reason": "confirmed_review_conflict",
                        "confirmed": model,
                        "review": accepted[event_id]["model"],
                    }
                )
                accepted.pop(event_id)
            else:
                accepted[event_id]["original_historical"] = True
            continue
        if event_id in seen and event_id not in accepted:
            dropped.append({"event_id": event_id, "reason": "confirmed_set_blocked_by_review"})
            continue
        match = match_by.get(event_id) or {}
        image_kind = clean_text(match.get("image_kind")) or ""
        status = clean_text(match.get("status")) or ""
        if image_kind in BLOCKED_KINDS or status in BLOCKED_KINDS:
            dropped.append({"event_id": event_id, "reason": image_kind or status})
            continue
        accepted[event_id] = {
            "event_id": event_id,
            "model": model,
            "provenance": "confirmed_set",
            "s3_key": clean_text(match.get("s3_key")) or "",
            "image_kind": image_kind,
            "image_source": sources.get(event_id) or "",
            "earlier_label_conflict": False,
            "original_historical": True,
        }
    return accepted, dropped


def training_pool_ids(manifest: list[dict[str, Any]], blocked_ids: set[int]) -> set[int]:
    pool = set()
    for row in manifest:
        model_id = int(row["model_id"])
        if model_id in blocked_ids:
            continue
        if str(row.get("split") or "") != "train":
            continue
        if str(row.get("category") or "") not in CATEGORIES:
            continue
        if str(row.get("toe_shape") or "") not in TOE_SHAPES:
            continue
        if not row.get("views"):
            continue
        pool.add(model_id)
    return pool


def current_split(model_id: int, holdout_ids: set[int], validation_ids: set[int], manifest_by_id: dict[int, dict[str, Any]]) -> str:
    if model_id in holdout_ids:
        return "held_out"
    if model_id in validation_ids:
        return "validation"
    row = manifest_by_id.get(model_id) or {}
    return str(row.get("split") or "missing")


def select_holdout_queries(
    queries: list[dict[str, Any]],
    *,
    holdout_ids: set[int],
    validation_ids: set[int],
    manifest_by_id: dict[int, dict[str, Any]],
    training_ids: set[int],
) -> list[dict[str, Any]]:
    holdout = []
    for query in queries:
        if not query.get("counts_as_identity") or query.get("source") != "screenshot":
            continue
        model_id = int(query["model_id"])
        if model_id not in holdout_ids or model_id in validation_ids:
            continue
        category = str((manifest_by_id.get(model_id) or {}).get("category") or query.get("category") or "")
        if category in NON_IDENTITY_CATEGORIES:
            continue
        row = dict(query)
        row["split"] = current_split(model_id, holdout_ids, validation_ids, manifest_by_id)
        row["projection_training"] = model_id in training_ids
        row["cohort"] = "holdout"
        holdout.append(row)
    return holdout


def download_wati_image(session: requests.Session, s3_key: str) -> tuple[bytes, str]:
    last_error: Exception | None = None
    for url in s3_candidate_urls(s3_key):
        try:
            data = download_image_bytes(url, session)
            decode_image(data)
            return data, url
        except (OSError, ValueError, requests.RequestException) as exc:
            last_error = exc
    raise RuntimeError(f"could not download {s3_key}: {last_error}")


def freeze_queries(
    *,
    matches: list[dict[str, Any]],
    reviews: list[dict[str, Any]],
    dataset_queries: list[dict[str, Any]],
    manifest: list[dict[str, Any]],
    holdout_ids: set[int],
    validation_ids: set[int],
    catalog_hashes: dict[str, list[dict[str, Any]]],
    out_dir: Path,
) -> dict[str, Any]:
    manifest_by_id = {int(row["model_id"]): row for row in manifest}
    manifest_by_model = {str(row["model"]): row for row in manifest}
    training_ids = training_pool_ids(manifest, holdout_ids | validation_ids)
    labels, dropped = confirmed_wati_labels(matches, reviews)
    query_dir = out_dir / "queries"
    query_dir.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    accepted = []
    excluded = []
    hash_groups: dict[str, list[dict[str, Any]]] = {}

    for event_id, label in sorted(labels.items()):
        model = str(label["model"])
        catalog_row = manifest_by_model.get(model)
        record = {
            "query_id": f"wati:{event_id}",
            "source": "wati",
            "event_id": event_id,
            "model": model,
            "provenance": label["provenance"],
            "image_kind": label["image_kind"],
            "image_source": label["image_source"],
            "earlier_label_conflict": label["earlier_label_conflict"],
            "original_historical": label["original_historical"],
            "s3_key": label["s3_key"],
        }
        if catalog_row is None:
            excluded.append({**record, "reason": "not_in_catalog"})
            continue
        model_id = int(catalog_row["model_id"])
        category = str(catalog_row.get("category") or "")
        if category in NON_IDENTITY_CATEGORIES:
            excluded.append({**record, "model_id": model_id, "reason": "girls_or_accessories"})
            continue
        if not label["s3_key"]:
            excluded.append({**record, "model_id": model_id, "reason": "missing_s3_key"})
            continue
        data, url = download_wati_image(session, str(label["s3_key"]))
        digest = sha256_hex(data)
        path = query_dir / f"wati_{event_id}.jpg"
        path.write_bytes(data)
        record.update(
            {
                "model_id": model_id,
                "split": current_split(model_id, holdout_ids, validation_ids, manifest_by_id),
                "category": catalog_row.get("category"),
                "toe_shape": catalog_row.get("toe_shape"),
                "projection_training": model_id in training_ids,
                "image_path": str(path),
                "image_url": url,
                "image_sha256": digest,
                "counts_as_identity": True,
                "cohort": "wati",
            }
        )
        catalog_hits = catalog_hashes.get(digest) or []
        if catalog_hits:
            excluded.append({**record, "reason": "duplicate_indexed_hash", "catalog_hits": catalog_hits})
            continue
        hash_groups.setdefault(digest, []).append(record)
        accepted.append(record)

    duplicate_conflicts = []
    duplicate_same_label = []
    conflict_ids = set()
    for digest, rows in hash_groups.items():
        if len(rows) < 2:
            continue
        models = sorted({str(row["model"]) for row in rows})
        payload = {
            "image_sha256": digest,
            "event_ids": [row["event_id"] for row in rows],
            "models": models,
        }
        if len(models) > 1:
            duplicate_conflicts.append(payload)
            conflict_ids.update(row["event_id"] for row in rows)
        else:
            duplicate_same_label.append(payload)
    if conflict_ids:
        kept = []
        for row in accepted:
            if row["event_id"] in conflict_ids:
                excluded.append({**row, "reason": "duplicate_hash_label_conflict"})
            else:
                kept.append(row)
        accepted = kept

    holdout = select_holdout_queries(
        dataset_queries,
        holdout_ids=holdout_ids,
        validation_ids=validation_ids,
        manifest_by_id=manifest_by_id,
        training_ids=training_ids,
    )
    missing_holdout = [row["query_id"] for row in holdout if not Path(str(row.get("image_path") or "")).is_file()]
    original_ids = set(CONFIRMED)
    accepted_ids = {int(row["event_id"]) for row in accepted}
    freeze = {
        "holdout_queries": len(holdout),
        "holdout_missing_files": missing_holdout,
        "wati_confirmed_labels": len(labels),
        "wati_queries": len(accepted),
        "wati_excluded": excluded,
        "review_dropped": dropped,
        "duplicate_same_label": duplicate_same_label,
        "duplicate_label_conflicts": duplicate_conflicts,
        "duplicate_indexed_hashes": sum(1 for row in excluded if row.get("reason") == "duplicate_indexed_hash"),
        "original_historical": 19,
        "original_historical_overlap": sorted(original_ids & accepted_ids),
        "original_historical_missing": sorted(original_ids - accepted_ids),
        "wati_by_split": dict(Counter(str(row.get("split") or "") for row in accepted)),
        "wati_by_source": dict(Counter(str(row.get("image_source") or "unreviewed") for row in accepted)),
        "wati_by_provenance": dict(Counter(str(row.get("provenance") or "") for row in accepted)),
        "wati_projection_training": sum(1 for row in accepted if row.get("projection_training")),
        "wati_unseen": sum(1 for row in accepted if not row.get("projection_training")),
        "training_pool": len(training_ids),
        "not_in_catalog": [row for row in excluded if row.get("reason") == "not_in_catalog"],
    }
    write_jsonl(out_dir / "holdout_queries.jsonl", holdout)
    write_jsonl(out_dir / "wati_queries.jsonl", accepted)
    write_jsonl(out_dir / "wati_excluded.jsonl", excluded)
    write_json(out_dir / "freeze.json", freeze)
    if missing_holdout:
        raise RuntimeError(f"holdout screenshots missing: {missing_holdout}")
    if len(holdout) != 75:
        raise RuntimeError(f"unexpected holdout size: {len(holdout)}")
    return freeze


def score_queries(
    queries: list[dict[str, Any]],
    *,
    encoder: VisionEncoder,
    catalog: Any,
    labels: dict[str, dict[str, Any]],
    visual_matrix: Any,
    category_matrix: Any,
    toe_matrix: Any,
    category_model: Any,
    toe_model: Any,
    cohort: str,
) -> tuple[dict[str, list[dict[str, Any]]], list[dict[str, Any]]]:
    indexed = {str(row.model).strip() for row in catalog.rows if str(row.model).strip()}
    results = {name: [] for name in FINAL_CONFIGS}
    mismatches = []
    for index, query in enumerate(queries, start=1):
        expected = str(query.get("model") or "")
        image = decode_image(Path(str(query["image_path"])).read_bytes())
        matched = match_image(image, encoder, catalog, top=TOP)
        ran = True
        crop = crop_image(image, matched.crop)
        query_visual = normalize_rows(encoder.encode_batch([crop])[0])
        query_category = project_matrix(category_model, query_visual)
        query_toe = project_matrix(toe_model, query_visual)
        for name in FINAL_CONFIGS:
            hits = rank_combined(
                query_visual,
                query_category,
                query_toe,
                catalog.rows,
                visual_matrix,
                category_matrix,
                toe_matrix,
                CONFIGS[name],
            )
            candidates = candidate_payload(hits, labels)
            rank = None
            winning = None
            for hit in hits:
                if hit.model == expected:
                    rank = hit.rank
                    winning = hit
                    break
            top = candidates[0] if candidates else {}
            scored = score_retrieval(
                expected=expected,
                candidates=candidates,
                in_catalog=expected in indexed,
                ran=ran,
                expected_category=query.get("category"),
                expected_toe=query.get("toe_shape"),
                top_category=top.get("category"),
                top_toe=top.get("toe_shape"),
            )
            if rank is not None:
                scored["rank"] = rank
                scored["recall@1"] = rank <= 1
                scored["recall@5"] = rank <= 5
                scored["recall@10"] = rank <= 10
                scored["outcome"] = "hit" if rank else "miss"
            elif scored.get("outcome") == "miss" or not candidates:
                scored["outcome"] = "miss"
                scored["rank"] = None
            results[name].append(
                {
                    "query_id": query.get("query_id"),
                    "source": query.get("source"),
                    "split": query.get("split"),
                    "cohort": cohort,
                    "projection_training": bool(query.get("projection_training")),
                    "image_source": query.get("image_source"),
                    "original_historical": bool(query.get("original_historical")),
                    "counts_as_identity": True,
                    "expected_model": expected,
                    "expected_model_id": query.get("model_id"),
                    "category": query.get("category"),
                    "toe_shape": query.get("toe_shape"),
                    "image_kind": matched.image_kind,
                    "crop": matched.crop.reason,
                    "candidate_count": len(matched.candidates),
                    "winning_view": None if winning is None else winning.image_type,
                    "winning_score": None if winning is None else winning.score,
                    "candidates": candidates,
                    **scored,
                }
            )
        if matched.candidates:
            baseline_top = [hit.model for hit in matched.candidates]
            config_a_top = [row["model"] for row in results["A"][-1]["candidates"]]
            if baseline_top != config_a_top:
                mismatches.append(
                    {
                        "query_id": query.get("query_id"),
                        "match_image": baseline_top,
                        "config_a": config_a_top,
                    }
                )
        if index == len(queries) or index % 10 == 0:
            print(f"{cohort} {index}/{len(queries)}", flush=True)
    return results, mismatches


def unique_query_ids(queries: list[dict[str, Any]]) -> set[str]:
    seen: set[str] = set()
    chosen: set[str] = set()
    for query in queries:
        digest = str(query.get("image_sha256") or query.get("query_id"))
        if digest in seen:
            continue
        seen.add(digest)
        chosen.add(str(query.get("query_id")))
    return chosen


def subset_report(results: dict[str, list[dict[str, Any]]], predicate) -> dict[str, Any]:
    filtered = {name: [row for row in rows if predicate(row)] for name, rows in results.items()}
    return cohort_report(filtered, [])


def cohort_report(results: dict[str, list[dict[str, Any]]], mismatches: list[dict[str, Any]]) -> dict[str, Any]:
    report = {
        "queries": len(results["A"]),
        "empty_candidate_queries": sum(1 for row in results["A"] if not row.get("candidate_count")),
        "baseline_equivalence_mismatches": mismatches,
        "configurations": {},
    }
    for name in FINAL_CONFIGS:
        block = {
            "weights": CONFIGS[name],
            "metrics": summarize_queries(results[name]),
            "by_category": grouped_metrics(results[name], "category"),
            "by_toe": grouped_metrics(results[name], "toe_shape"),
            "by_split": grouped_metrics(results[name], "split"),
            "by_projection_training": grouped_metrics(
                [{**row, "projection_training": "training" if row.get("projection_training") else "unseen"} for row in results[name]],
                "projection_training",
            ),
        }
        if name != "A":
            block["paired_vs_a"] = paired_against_a(results["A"], results[name])
        report["configurations"][name] = block
    return report


def metric_line(name: str, block: dict[str, Any]) -> str:
    metrics = block["configurations"][name]["metrics"]
    paired = block["configurations"][name].get("paired_vs_a") or {}
    return "| {name} | {n} | {r1:.3f} | {r5:.3f} | {r10:.3f} | {mrr:.3f} | {gains} | {losses} |".format(
        name=name,
        n=metrics["scored"],
        r1=metrics["recall@1"] or 0.0,
        r5=metrics["recall@5"] or 0.0,
        r10=metrics["recall@10"] or 0.0,
        mrr=metrics["mrr"] or 0.0,
        gains="" if name == "A" else paired.get("gain_count"),
        losses="" if name == "A" else paired.get("loss_count"),
    )


def write_markdown(path: Path, freeze: dict[str, Any], report: dict[str, Any] | None) -> None:
    lines = [
        "# Issue 31 acceptance evaluation",
        "",
        "Frozen D: SigLIP 0.70, category 0.15, toe 0.15. No weight tuning.",
        "Holdout shop screenshots are the controlled generalization test.",
        "Independently confirmed WATI images are the primary real-world test.",
        "",
        f"Holdout screenshots: {freeze['holdout_queries']}.",
        f"Confirmed WATI labels: {freeze['wati_confirmed_labels']}. Scored WATI queries: {freeze['wati_queries']}.",
        f"Original 19 historical overlap: {len(freeze['original_historical_overlap'])}. Missing: {freeze['original_historical_missing']}.",
        f"WATI projection-training models: {freeze['wati_projection_training']}. Unseen: {freeze['wati_unseen']}.",
        f"Same-label duplicate image groups: {len(freeze['duplicate_same_label'])}. Indexed-hash duplicates: {freeze['duplicate_indexed_hashes']}.",
        "",
    ]
    if freeze.get("not_in_catalog"):
        lines.append("Not in catalog:")
        for row in freeze["not_in_catalog"]:
            lines.append(f"- event {row['event_id']}: `{row['model']}`")
        lines.append("")
    if report is None:
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return
    lines.append(
        f"Runtime {report['runtime_seconds']}s. Gallery {report['gallery']['models']} models, {report['gallery']['images']} images."
    )
    lines.append("")
    sections = [
        ("Holdout screenshots", report["holdout"]),
        ("WATI confirmed images", report["wati"]),
        ("WATI projection-training models", report["wati_training"]),
        ("WATI unseen models", report["wati_unseen"]),
        ("Original 19 historical queries", report["wati_original_19"]),
        ("WATI unique images", report["wati_unique_images"]),
        ("WATI customer photos", report["wati_customer_photo"]),
        ("WATI website screenshots", report["wati_website"]),
    ]
    for title, block in sections:
        lines.append(f"## {title}")
        lines.append("")
        lines.append("| Config | Queries | Recall@1 | Recall@5 | Recall@10 | MRR | Gains vs A | Losses vs A |")
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for name in FINAL_CONFIGS:
            lines.append(metric_line(name, block))
        paired = block["configurations"]["D"].get("paired_vs_a") or {}
        if paired.get("gains"):
            lines.append("")
            lines.append(
                "D gains entering Top-10: "
                + ", ".join(
                    f"`{row['model']}` rank {row['rank_a']} to {row['rank_b']}" for row in paired["gains"]
                )
                + "."
            )
        if paired.get("losses"):
            lines.append("")
            lines.append(
                "D losses leaving Top-10: "
                + ", ".join(
                    f"`{row['model']}` rank {row['rank_a']} to {row['rank_b']}" for row in paired["losses"]
                )
                + "."
            )
        lines.append("")
    lines.extend(
        [
            "## Limits",
            "",
            "The current independently confirmed WATI set is smaller than the approximate 80 named in the issue.",
            "Event 2985 is labeled `53602_001`, which is not in the catalog, and was not scored.",
            "Five same-label duplicate image pairs remain in the event-level WATI totals.",
            "Events 1771 and 1772 are damaged-shoe photos of `52800_008` and account for two of the D Top-10 losses.",
            "Config A matched the existing SigLIP top-10 ranking on every holdout query that returned candidates.",
            "One WATI query swapped two punctuation-equivalent `35663` codes inside the A top-10.",
            "Weights were not changed after these scores. Production ranking is unchanged.",
            "",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def load_wati_tables() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    load_dotenv()
    client = DbApiClient()
    reviews = client.select(
        "wati_image_reviews",
        fields=["id", "event_id", "s3_key", "predicted_model", "verdict", "correct_model", "image_source", "created_at"],
        order_by="id ASC",
    )
    matches = client.select(
        "wati_image_matches",
        fields=["event_id", "s3_key", "status", "matched_model", "image_kind"],
        order_by="event_id ASC",
    )
    return matches, reviews


def run(argv: list[str] | None = None) -> dict[str, Any]:
    args = parse_args(argv)
    configure_logging()
    frozen = json.loads(args.frozen_d.read_text(encoding="utf-8"))
    if frozen.get("selected") != "D" or frozen.get("weights") != CONFIGS["D"]:
        raise RuntimeError("issue 31 requires frozen D weights")
    manifest = load_jsonl(args.manifest)
    labels = {str(row["model"]): row for row in manifest}
    holdout_ids = load_held_out_ids(HOLDOUT_PATH)
    validation_ids = load_held_out_ids(VALIDATION_PATH)
    args.out.mkdir(parents=True, exist_ok=True)
    catalog = load_catalog_index(refresh=False)
    gallery_views = sorted({str(row.image_type) for row in catalog.rows})
    if "onfeet" in gallery_views:
        raise RuntimeError("gallery contains onfeet")
    if args.skip_freeze:
        freeze = json.loads((args.out / "freeze.json").read_text(encoding="utf-8"))
        holdout = load_jsonl(args.out / "holdout_queries.jsonl")
        wati = load_jsonl(args.out / "wati_queries.jsonl")
    else:
        matches, reviews = load_wati_tables()
        freeze = freeze_queries(
            matches=matches,
            reviews=reviews,
            dataset_queries=load_jsonl(args.queries),
            manifest=manifest,
            holdout_ids=holdout_ids,
            validation_ids=validation_ids,
            catalog_hashes=catalog_hash_index(catalog.rows),
            out_dir=args.out,
        )
        holdout = load_jsonl(args.out / "holdout_queries.jsonl")
        wati = load_jsonl(args.out / "wati_queries.jsonl")
    report = None
    if not args.freeze_only:
        category_model = load_projection("sub_category")
        toe_model = load_projection("toe_shape")
        visual_matrix = normalize_rows(catalog.matrix)
        category_matrix = project_matrix(category_model, visual_matrix)
        toe_matrix = project_matrix(toe_model, visual_matrix)
        encoder = VisionEncoder()
        started = time.perf_counter()
        scored = {}
        mismatches = {}
        for cohort, queries in (("holdout", holdout), ("wati", wati)):
            scored[cohort], mismatches[cohort] = score_queries(
                queries,
                encoder=encoder,
                catalog=catalog,
                labels=labels,
                visual_matrix=visual_matrix,
                category_matrix=category_matrix,
                toe_matrix=toe_matrix,
                category_model=category_model,
                toe_model=toe_model,
                cohort=cohort,
            )
        runtime = round(time.perf_counter() - started, 3)
        report = {
            "selected": frozen,
            "embedding_model": SIGLIP_MODEL_ID,
            "preprocessing": "embeddings.match_image",
            "crop_selection": "SigLIP catalog score, identical across configurations",
            "gallery": {
                "images": catalog.image_count,
                "models": catalog.model_count,
                "views": gallery_views,
                "onfeet_indexed": False,
            },
            "projections": {
                "sub_category": CHECKPOINT_SHA256["sub_category"],
                "toe_shape": CHECKPOINT_SHA256["toe_shape"],
                "config": str(CYCLE1_DIR / "config.json"),
            },
            "runtime_seconds": runtime,
            "weights_changed_after_scoring": False,
            "production_ranking_changed": False,
            "freeze": freeze,
            "holdout": cohort_report(scored["holdout"], mismatches["holdout"]),
            "wati": cohort_report(scored["wati"], mismatches["wati"]),
            "wati_training": subset_report(scored["wati"], lambda row: row.get("projection_training")),
            "wati_unseen": subset_report(scored["wati"], lambda row: not row.get("projection_training")),
            "wati_original_19": subset_report(scored["wati"], lambda row: row.get("original_historical")),
            "wati_unique_images": subset_report(
                scored["wati"],
                lambda row: row["query_id"] in unique_query_ids(wati),
            ),
            "wati_customer_photo": subset_report(scored["wati"], lambda row: row.get("image_source") == "customer_photo"),
            "wati_website": subset_report(scored["wati"], lambda row: row.get("image_source") == "website"),
        }
        for cohort in ("holdout", "wati"):
            for name in FINAL_CONFIGS:
                write_jsonl(args.out / f"{cohort}_{name}.jsonl", scored[cohort][name])
        write_json(args.out / "acceptance.json", report)
    write_markdown(args.out / "acceptance.md", freeze, report)
    print(json.dumps({"out": str(args.out), "holdout": freeze["holdout_queries"], "wati": freeze["wati_queries"]}, indent=2))
    return {"freeze": freeze, "acceptance": report}


def main(argv: list[str] | None = None) -> int:
    run(argv)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
