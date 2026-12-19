"""Issue 28 cycle 1: freeze validation on-feet queries and score A-D.

Usage:
    python -m evaluation.issue28_cycle1
    python -m evaluation.issue28_cycle1 --freeze-only

On-feet stays out of the gallery. Holdout and historical queries are not scored.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import requests
import torch

from data.config import LOCAL_ROOT
from data.prepare_metric_catalog import HOLDOUT_PATH, load_held_out_ids
from embeddings.catalog_index import load_catalog_index
from embeddings.isolate import crop_image
from embeddings.match_image import match_image
from embeddings.vision_encoder import SIGLIP_MODEL_ID, VisionEncoder
from embeddings.worker import configure_logging, decode_image, download_image_bytes, sha256_hex
from evaluation.combined_similarity import (
    CONFIGS,
    isolation_errors,
    normalize_rows,
    project_matrix,
    rank_combined,
)
from evaluation.image_match import catalog_image_url
from evaluation.negative_review import latest_manifest, load_jsonl
from evaluation.recognition_metrics import score_retrieval, summarize_queries
from evaluation.w26_packshot import alias_codes, cdn_filenames, parse_packshot_name, reconcile_model
from training.metric_projection import LinearProjection

VALIDATION_PATH = HOLDOUT_PATH.with_name("metric_validation_ids.json")
CYCLE1_DIR = LOCAL_ROOT / "outputs" / "recognition_eval" / "projections" / "cycle1"
FROZEN_MANIFEST = (
    LOCAL_ROOT
    / "outputs"
    / "recognition_eval"
    / "manifests"
    / "20261219T114202Z-fbe934091c1d20e1"
    / "manifest.jsonl"
)
OUT_DIR = LOCAL_ROOT / "outputs" / "recognition_eval" / "issue28_cycle1"
IMAGE_BASE = "https://media.adler.co.il/app/products"
INDEXED_VIEWS = ("main", "pers", "side", "det")
EXPECTED_QUERIES = 157
TOP = 10
CHECKPOINT_SHA256 = {
    "sub_category": "231A5B0D2C39336D5B56B0C1D34EA4AE88AE08C538CFC9900E7382F35318EF53",
    "toe_shape": "8956F9E21697320834443F4D41A1DBB657D8DC529FFCD7B8E3B05812715E3F85",
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Freeze validation on-feet queries and run issue 28 cycle 1")
    parser.add_argument("--manifest", type=Path, default=FROZEN_MANIFEST)
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    parser.add_argument("--freeze-only", action="store_true")
    parser.add_argument("--skip-freeze", action="store_true")
    parser.add_argument("--workers", type=int, default=8)
    return parser.parse_args(argv)


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest().upper()


def eligible_validation(manifest: list[dict[str, Any]], validation_ids: set[int]) -> list[dict[str, Any]]:
    rows = []
    for row in manifest:
        model_id = int(row["model_id"])
        if model_id not in validation_ids:
            continue
        if str(row.get("category") or "") in {"Girls", "Accessories"}:
            continue
        rows.append(row)
    return rows


def find_onfeet(session: requests.Session, model: str) -> dict[str, Any] | None:
    for name in cdn_filenames(model, "onfeet"):
        url = f"{IMAGE_BASE}/{name}"
        try:
            data = download_image_bytes(url, session)
        except (OSError, ValueError, requests.RequestException):
            continue
        decode_image(data)
        parsed = parse_packshot_name(name)
        return {
            "url": url,
            "filename": name,
            "bytes": data,
            "sha256": sha256_hex(data),
            "parsed_code": parsed.get("model_code"),
            "parsed_view": parsed.get("view"),
        }
    return None


def indexed_view_hashes(
    session: requests.Session,
    model: str,
    views: list[str],
) -> dict[str, str]:
    found = {}
    for view in views:
        names = [catalog_image_url(model, view).rsplit("/", 1)[-1]]
        for alias in sorted(alias_codes(model)):
            name = catalog_image_url(alias, view).rsplit("/", 1)[-1]
            if name not in names:
                names.append(name)
        for name in names:
            url = f"{IMAGE_BASE}/{name}"
            try:
                data = download_image_bytes(url, session)
            except (OSError, ValueError, requests.RequestException):
                continue
            found[view] = sha256_hex(data)
            break
    return found


def association_decision(model: str, model_id: int, association: dict[str, Any]) -> tuple[bool, str]:
    """Accept the filename when it names this catalog code, even if the other spelling is a different model."""
    status = str(association.get("status") or "")
    matches = list(association.get("matches") or [])
    exact = any(str(item.get("model") or "") == model and int(item.get("model_id") or 0) == model_id for item in matches)
    if status == "exact" and int(association.get("model_id") or 0) == model_id and str(association.get("model") or "") == model:
        return True, "exact"
    if status == "ambiguous" and exact and str(association.get("model") or "") == model:
        return True, "exact_distinct_alias_spelling"
    if status == "alias" and int(association.get("model_id") or 0) == model_id:
        return True, "alias"
    return False, status or "missing"


def freeze_queries(
    *,
    manifest: list[dict[str, Any]],
    validation_ids: set[int],
    holdout_ids: set[int],
    catalog_hashes: dict[str, list[dict[str, Any]]],
    out_dir: Path,
    workers: int,
) -> dict[str, Any]:
    eligible = eligible_validation(manifest, validation_ids)
    models_by_code = {str(row["model"]): int(row["model_id"]) for row in manifest}
    image_dir = out_dir / "queries"
    image_dir.mkdir(parents=True, exist_ok=True)

    def one(row: dict[str, Any]) -> dict[str, Any]:
        session = requests.Session()
        try:
            found = find_onfeet(session, str(row["model"]))
            view_hashes = indexed_view_hashes(session, str(row["model"]), list(row.get("views") or INDEXED_VIEWS))
            return {"row": row, "found": found, "view_hashes": view_hashes, "error": None}
        except Exception as exc:
            return {"row": row, "found": None, "view_hashes": {}, "error": str(exc)}
        finally:
            session.close()

    scanned = []
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = [pool.submit(one, row) for row in eligible]
        done = 0
        for future in as_completed(futures):
            scanned.append(future.result())
            done += 1
            if done == len(eligible) or done % 50 == 0:
                print(f"freeze scan {done}/{len(eligible)}", flush=True)

    queries = []
    uncovered = []
    problems = []
    for item in sorted(scanned, key=lambda entry: int(entry["row"]["model_id"])):
        row = item["row"]
        model = str(row["model"])
        model_id = int(row["model_id"])
        if item["error"]:
            problems.append({"model": model, "reason": "scan_error", "detail": item["error"]})
            continue
        found = item["found"]
        if found is None:
            uncovered.append(
                {
                    "model_id": model_id,
                    "model": model,
                    "category": row.get("category"),
                    "toe_shape": row.get("toe_shape"),
                    "reason": "missing_onfeet",
                }
            )
            continue
        parsed_code = str(found.get("parsed_code") or "")
        association = reconcile_model(parsed_code, models_by_code)
        accepted, association_status = association_decision(model, model_id, association)
        reasons = []
        if found.get("parsed_view") != "onfeet":
            reasons.append("filename_view")
        if not accepted:
            reasons.append(f"association_{association.get('status')}")
        if model_id not in validation_ids:
            reasons.append("not_validation")
        if model_id in holdout_ids:
            reasons.append("holdout")
        catalog_matches = catalog_hashes.get(found["sha256"]) or []
        if catalog_matches:
            reasons.append("duplicates_indexed_hash")
        own_matches = [view for view, digest in item["view_hashes"].items() if digest == found["sha256"]]
        if own_matches:
            reasons.append("duplicates_own_indexed_view")
        if reasons:
            problems.append(
                {
                    "model": model,
                    "model_id": model_id,
                    "url": found["url"],
                    "sha256": found["sha256"],
                    "reasons": reasons,
                    "catalog_matches": catalog_matches,
                    "own_matches": own_matches,
                    "association": association,
                }
            )
            continue
        image_path = image_dir / f"{model_id}_onfeet.jpg"
        image_path.write_bytes(found["bytes"])
        queries.append(
            {
                "query_id": f"onfeet:{model_id}",
                "source": "onfeet",
                "model": model,
                "model_id": model_id,
                "split": "validation",
                "category": row.get("category"),
                "toe_shape": row.get("toe_shape"),
                "image_path": str(image_path),
                "image_url": found["url"],
                "filename": found["filename"],
                "sha256": found["sha256"],
                "association": association_status,
                "association_matches": association.get("matches") or [],
                "counts_as_identity": True,
                "catalog_overlap": False,
            }
        )

    isolation = isolation_errors(
        queries,
        validation_ids=validation_ids,
        holdout_ids=holdout_ids,
        gallery_views=INDEXED_VIEWS,
    )
    report = {
        "eligible_validation": len(eligible),
        "queries": len(queries),
        "uncovered": len(uncovered),
        "problems": problems,
        "isolation_errors": isolation,
        "expected_queries": EXPECTED_QUERIES,
        "uncovered_categories": dict(Counter(row["category"] for row in uncovered)),
        "uncovered_toes": dict(Counter(row["toe_shape"] for row in uncovered)),
        "query_categories": dict(Counter(row["category"] for row in queries)),
        "query_toes": dict(Counter(row["toe_shape"] for row in queries)),
        "duplicate_indexed_hashes": sum(1 for row in problems if "duplicates_indexed_hash" in row.get("reasons", [])),
        "association_failures": sum(
            1 for row in problems if any(str(reason).startswith("association") for reason in row.get("reasons", []))
        ),
    }
    write_jsonl(out_dir / "queries.jsonl", queries)
    write_jsonl(out_dir / "uncovered.jsonl", uncovered)
    write_json(out_dir / "freeze.json", report)
    if problems or isolation or len(queries) != EXPECTED_QUERIES:
        raise RuntimeError(
            "validation on-feet freeze failed: "
            f"queries={len(queries)} problems={len(problems)} isolation={isolation}"
        )
    return report


def catalog_hash_index(catalog_rows: list[Any]) -> dict[str, list[dict[str, Any]]]:
    index: dict[str, list[dict[str, Any]]] = {}
    for row in catalog_rows:
        digest = str(row.image_hash or "").strip()
        if not digest:
            continue
        index.setdefault(digest, []).append(
            {"model": row.model, "model_id": row.model_id, "image_type": row.image_type}
        )
    return index


def load_projection(name: str) -> LinearProjection:
    path = CYCLE1_DIR / f"{name}_cycle1.pt"
    digest = file_sha256(path)
    expected = CHECKPOINT_SHA256[name]
    if digest != expected:
        raise RuntimeError(f"{path.name} SHA256 {digest} does not match frozen {expected}")
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    config = checkpoint.get("config") or {}
    model = LinearProjection(
        int(config.get("input_dim") or 768),
        int(config.get("output_dim") or 128),
        bias=bool(config.get("bias", True)),
    )
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model


def candidate_payload(hits: list[Any], labels: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    payload = []
    for hit in hits[:TOP]:
        label = labels.get(hit.model) or {}
        payload.append(
            {
                "rank": hit.rank,
                "model": hit.model,
                "model_id": hit.model_id,
                "score": hit.score,
                "image_type": hit.image_type,
                "visual": hit.visual,
                "category_score": hit.category,
                "toe_score": hit.toe,
                "category": label.get("category"),
                "toe_shape": label.get("toe_shape"),
            }
        )
    return payload


def paired_against_a(baseline: list[dict[str, Any]], current: list[dict[str, Any]]) -> dict[str, Any]:
    before = {str(row["query_id"]): row for row in baseline}
    after = {str(row["query_id"]): row for row in current}
    shared = sorted(set(before) & set(after))
    gains = []
    losses = []
    unchanged_hit = 0
    unchanged_miss = 0
    for query_id in shared:
        left = before[query_id]
        right = after[query_id]
        left_hit = bool(left.get("recall@10"))
        right_hit = bool(right.get("recall@10"))
        record = {
            "query_id": query_id,
            "model": left.get("expected_model"),
            "category": left.get("category"),
            "toe_shape": left.get("toe_shape"),
            "rank_a": left.get("rank"),
            "rank_b": right.get("rank"),
        }
        if not left_hit and right_hit:
            gains.append(record)
        elif left_hit and not right_hit:
            losses.append(record)
        elif left_hit and right_hit:
            unchanged_hit += 1
        else:
            unchanged_miss += 1
    return {
        "paired": len(shared),
        "gains": gains,
        "losses": losses,
        "gain_count": len(gains),
        "loss_count": len(losses),
        "unchanged_hit": unchanged_hit,
        "unchanged_miss": unchanged_miss,
        "net_recall@10": len(gains) - len(losses),
    }


def grouped_metrics(rows: list[dict[str, Any]], field: str) -> dict[str, Any]:
    names = sorted({str(row.get(field) or "") for row in rows})
    return {name: summarize_queries([row for row in rows if str(row.get(field) or "") == name]) for name in names}


def evaluate_cycle(
    *,
    queries: list[dict[str, Any]],
    manifest: list[dict[str, Any]],
    validation_ids: set[int],
    holdout_ids: set[int],
    out_dir: Path,
) -> dict[str, Any]:
    isolation = isolation_errors(
        queries,
        validation_ids=validation_ids,
        holdout_ids=holdout_ids,
        gallery_views=INDEXED_VIEWS,
    )
    if isolation:
        raise RuntimeError(f"split isolation failed: {isolation}")
    catalog = load_catalog_index(refresh=False)
    gallery_views = sorted({str(row.image_type) for row in catalog.rows})
    if "onfeet" in gallery_views:
        raise RuntimeError("gallery contains onfeet")
    labels = {str(row["model"]): row for row in manifest}
    category_model = load_projection("sub_category")
    toe_model = load_projection("toe_shape")
    visual_matrix = normalize_rows(catalog.matrix)
    category_matrix = project_matrix(category_model, visual_matrix)
    toe_matrix = project_matrix(toe_model, visual_matrix)
    encoder = VisionEncoder()
    session = requests.Session()
    started = time.perf_counter()
    results = {name: [] for name in CONFIGS}
    baseline_mismatches = []
    indexed = {str(row.model).strip() for row in catalog.rows if str(row.model).strip()}
    excluded_gallery = sorted(
        {
            str(row["model"])
            for row in manifest
            if str(row.get("category") or "") in {"Girls", "Accessories"} and str(row["model"]) in indexed
        }
    )

    for index, query in enumerate(queries, start=1):
        expected = str(query.get("model") or "")
        image = decode_image(Path(str(query["image_path"])).read_bytes())
        matched = match_image(image, encoder, catalog, top=TOP)
        ran = bool(matched.candidates)
        query_visual = None
        if ran:
            crop = crop_image(image, matched.crop)
            query_visual = normalize_rows(encoder.encode_batch([crop])[0])
            query_category = project_matrix(category_model, query_visual)
            query_toe = project_matrix(toe_model, query_visual)
        for name, weights in CONFIGS.items():
            hits = []
            candidates = []
            rank = None
            winning = None
            if ran and query_visual is not None:
                hits = rank_combined(
                    query_visual,
                    query_category,
                    query_toe,
                    catalog.rows,
                    visual_matrix,
                    category_matrix,
                    toe_matrix,
                    weights,
                )
                candidates = candidate_payload(hits, labels)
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
            results[name].append(
                {
                    "query_id": query.get("query_id"),
                    "source": "onfeet",
                    "split": "validation",
                    "counts_as_identity": True,
                    "expected_model": expected,
                    "expected_model_id": query.get("model_id"),
                    "category": query.get("category"),
                    "toe_shape": query.get("toe_shape"),
                    "image_kind": matched.image_kind,
                    "crop": matched.crop.reason,
                    "winning_view": None if winning is None else winning.image_type,
                    "winning_score": None if winning is None else winning.score,
                    "candidates": candidates,
                    **scored,
                }
            )
        if ran:
            baseline_top = [hit.model for hit in matched.candidates]
            config_a_top = [row["model"] for row in results["A"][-1]["candidates"]]
            if baseline_top != config_a_top:
                baseline_mismatches.append(
                    {
                        "query_id": query.get("query_id"),
                        "match_image": baseline_top,
                        "config_a": config_a_top,
                    }
                )
        if index == len(queries) or index % 10 == 0:
            print(f"queries {index}/{len(queries)}", flush=True)

    runtime = round(time.perf_counter() - started, 3)
    report = {
        "cycle": 1,
        "embedding_model": SIGLIP_MODEL_ID,
        "preprocessing": "embeddings.match_image",
        "crop_selection": "SigLIP catalog score, identical across configurations",
        "gallery": {
            "images": catalog.image_count,
            "models": catalog.model_count,
            "views": gallery_views,
            "onfeet_indexed": False,
            "excluded_training_models_in_gallery": len(excluded_gallery),
            "excluded_training_scoring": (
                "Girls and Accessories stay in the gallery and receive the same "
                "per-view SigLIP, category, and toe scores. They were not used to train the projections."
            ),
        },
        "projections": {
            "sub_category": {
                "path": str(CYCLE1_DIR / "sub_category_cycle1.pt"),
                "sha256": CHECKPOINT_SHA256["sub_category"],
            },
            "toe_shape": {
                "path": str(CYCLE1_DIR / "toe_shape_cycle1.pt"),
                "sha256": CHECKPOINT_SHA256["toe_shape"],
            },
            "config": str(CYCLE1_DIR / "config.json"),
        },
        "queries": len(queries),
        "runtime_seconds": runtime,
        "baseline_equivalence_mismatches": baseline_mismatches,
        "configurations": {},
    }
    for name, rows in results.items():
        write_jsonl(out_dir / f"results_{name}.jsonl", rows)
        block = {
            "weights": CONFIGS[name],
            "metrics": summarize_queries(rows),
            "by_category": grouped_metrics(rows, "category"),
            "by_toe": grouped_metrics(rows, "toe_shape"),
        }
        if name != "A":
            block["paired_vs_a"] = paired_against_a(results["A"], rows)
        report["configurations"][name] = block
    write_json(out_dir / "cycle1.json", report)
    return report


def write_markdown(path: Path, freeze: dict[str, Any], report: dict[str, Any] | None) -> None:
    lines = [
        "# Issue 28 cycle 1",
        "",
        f"Frozen validation on-feet queries: {freeze['queries']}. Uncovered eligible validation models: {freeze['uncovered']}.",
        "On-feet stayed out of the gallery. Holdout and historical queries were not scored.",
        "",
    ]
    if report is None:
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return
    lines.append(f"Runtime {report['runtime_seconds']}s. Gallery {report['gallery']['models']} models, {report['gallery']['images']} images.")
    lines.append("")
    lines.append("| Config | Recall@1 | Recall@5 | Recall@10 | MRR | Gains vs A | Losses vs A |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for name in ("A", "B", "C", "D"):
        metrics = report["configurations"][name]["metrics"]
        paired = report["configurations"][name].get("paired_vs_a") or {}
        lines.append(
            "| {name} | {r1:.3f} | {r5:.3f} | {r10:.3f} | {mrr:.3f} | {gains} | {losses} |".format(
                name=name,
                r1=metrics["recall@1"] or 0.0,
                r5=metrics["recall@5"] or 0.0,
                r10=metrics["recall@10"] or 0.0,
                mrr=metrics["mrr"] or 0.0,
                gains="" if name == "A" else paired.get("gain_count"),
                losses="" if name == "A" else paired.get("loss_count"),
            )
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(argv: list[str] | None = None) -> dict[str, Any]:
    args = parse_args(argv)
    configure_logging()
    manifest_path = args.manifest if args.manifest.is_file() else latest_manifest()
    manifest = load_jsonl(manifest_path)
    validation_ids = load_held_out_ids(VALIDATION_PATH)
    holdout_ids = load_held_out_ids(HOLDOUT_PATH)
    args.out.mkdir(parents=True, exist_ok=True)
    catalog = load_catalog_index(refresh=False)
    if args.skip_freeze:
        freeze = json.loads((args.out / "freeze.json").read_text(encoding="utf-8"))
        queries = load_jsonl(args.out / "queries.jsonl")
    else:
        freeze = freeze_queries(
            manifest=manifest,
            validation_ids=validation_ids,
            holdout_ids=holdout_ids,
            catalog_hashes=catalog_hash_index(catalog.rows),
            out_dir=args.out,
            workers=args.workers,
        )
        queries = load_jsonl(args.out / "queries.jsonl")
    report = None
    if not args.freeze_only:
        report = evaluate_cycle(
            queries=queries,
            manifest=manifest,
            validation_ids=validation_ids,
            holdout_ids=holdout_ids,
            out_dir=args.out,
        )
    write_markdown(args.out / "cycle1.md", freeze, report)
    payload = {"freeze": freeze, "cycle1": report, "out": str(args.out)}
    print(json.dumps({"out": payload["out"], "queries": freeze["queries"], "uncovered": freeze["uncovered"]}, indent=2))
    return payload


def main(argv: list[str] | None = None) -> int:
    run(argv)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
