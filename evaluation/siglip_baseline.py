"""Frozen SigLIP baseline over a recognition evaluation manifest.

Usage:
    python -m evaluation.siglip_baseline
    python -m evaluation.siglip_baseline --sources historical

Uses the existing customer-image preprocessor and the current catalog index.
Retrieval size stays at 10. Verifier decisions are optional and scored apart
from Recall@K. Catalog packshots stay in the structural block.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import requests

from data.config import LOCAL_ROOT, load_dotenv
from embeddings.catalog_index import load_catalog_index
from embeddings.match_image import match_image
from embeddings.vision_encoder import VisionEncoder
from embeddings.worker import configure_logging, decode_image, download_image_bytes
from evaluation.recognition_metrics import paired_baseline, score_retrieval, summarize_baseline

DEFAULT_QUERIES = LOCAL_ROOT / "outputs" / "recognition_eval" / "dataset" / "queries.jsonl"
DEFAULT_MANIFEST = LOCAL_ROOT / "outputs" / "recognition_eval" / "dataset" / "manifest.jsonl"
DEFAULT_OUT = LOCAL_ROOT / "outputs" / "recognition_eval" / "baseline"
TOP = 10


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the frozen SigLIP recognition baseline")
    parser.add_argument("--queries", type=Path, default=DEFAULT_QUERIES)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--sources", default="historical,screenshot,catalog")
    parser.add_argument("--verifier", type=Path, default=None, help="Optional JSONL of verifier decisions")
    parser.add_argument("--refresh-catalog", action="store_true", help="Reload the catalog index from stored rows")
    parser.add_argument("--compare", type=Path, default=None, help="Earlier results.jsonl for a paired comparison")
    return parser.parse_args(argv)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def labels_by_model(manifest: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    labels = {}
    for row in manifest:
        code = str(row.get("model") or "").strip()
        if code:
            labels[code] = row
    return labels


def load_verifier(path: Path | None) -> dict[str, dict[str, Any]]:
    if path is None:
        return {}
    decisions = {}
    for row in load_jsonl(path):
        query_id = str(row.get("query_id") or "")
        if query_id:
            decisions[query_id] = row
    return decisions


def load_query_image(query: dict[str, Any], session: requests.Session) -> Any:
    path = str(query.get("image_path") or "")
    if path:
        return decode_image(Path(path).read_bytes())
    url = str(query.get("image_url") or "")
    if url:
        return decode_image(download_image_bytes(url, session))
    return None


def candidate_payload(hits: list[Any], labels: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    payload = []
    for hit in hits:
        code = str(getattr(hit, "model", "") or "")
        label = labels.get(code) or {}
        payload.append(
            {
                "rank": int(hit.rank),
                "model": code,
                "model_id": getattr(hit, "model_id", None),
                "score": float(hit.model_score),
                "image_type": hit.best_image_type,
                "category": label.get("category"),
                "toe_shape": label.get("toe_shape"),
            }
        )
    return payload


def evaluate_query(
    query: dict[str, Any],
    *,
    encoder: VisionEncoder,
    catalog: Any,
    indexed: set[str],
    labels: dict[str, dict[str, Any]],
    session: requests.Session,
    verifier: dict[str, Any] | None,
) -> dict[str, Any]:
    expected = str(query.get("model") or "")
    in_catalog = expected in indexed
    ran = False
    candidates: list[dict[str, Any]] = []
    latency_ms = None
    error = None
    image_kind = None
    if not query.get("unavailable_reason"):
        try:
            image = load_query_image(query, session)
        except (OSError, ValueError, requests.RequestException) as exc:
            image = None
            error = str(exc)
        if image is not None:
            started = time.perf_counter()
            result = match_image(image, encoder, catalog, top=TOP)
            latency_ms = round((time.perf_counter() - started) * 1000.0, 1)
            candidates = candidate_payload(result.candidates, labels)
            image_kind = result.image_kind
            ran = True
    top = candidates[0] if candidates else {}
    scored = score_retrieval(
        expected=expected,
        candidates=candidates,
        in_catalog=in_catalog,
        ran=ran,
        expected_category=query.get("category"),
        expected_toe=query.get("toe_shape"),
        top_category=top.get("category"),
        top_toe=top.get("toe_shape"),
        verifier=verifier,
    )
    return {
        "query_id": query.get("query_id"),
        "source": query.get("source"),
        "split": query.get("split"),
        "counts_as_identity": bool(query.get("counts_as_identity")),
        "catalog_overlap": bool(query.get("catalog_overlap")),
        "expected_model": expected,
        "expected_model_id": query.get("model_id"),
        "category": query.get("category"),
        "toe_shape": query.get("toe_shape"),
        "provenance": query.get("provenance"),
        "unavailable_reason": query.get("unavailable_reason") or error,
        "image_kind": image_kind,
        "latency_ms": latency_ms,
        "candidates": candidates,
        **scored,
    }


def run(argv: list[str] | None = None) -> dict[str, Any]:
    args = parse_args(argv)
    configure_logging()
    load_dotenv()
    sources = {item.strip() for item in str(args.sources).split(",") if item.strip()}
    queries = [row for row in load_jsonl(args.queries) if row.get("source") in sources]
    labels = labels_by_model(load_jsonl(args.manifest))
    decisions = load_verifier(args.verifier)
    catalog = load_catalog_index(refresh=bool(args.refresh_catalog))
    indexed = {str(row.model).strip() for row in catalog.rows if str(row.model).strip()}
    encoder = VisionEncoder()
    session = requests.Session()
    results = []
    total = len(queries)
    for index, query in enumerate(queries, start=1):
        results.append(
            evaluate_query(
                query,
                encoder=encoder,
                catalog=catalog,
                indexed=indexed,
                labels=labels,
                session=session,
                verifier=decisions.get(str(query.get("query_id") or "")),
            )
        )
        if index == total or index % 50 == 0:
            print(f"queries {index}/{total}", flush=True)
    summary = summarize_baseline(results)
    report = {
        "dataset_queries": str(args.queries),
        "configuration": {
            "top": TOP,
            "preprocessing": "embeddings.match_image",
            "embedding_model": encoder.embedding_model,
            "siglip": "frozen",
            "verifier": bool(decisions),
        },
        "catalog": {
            "images": catalog.image_count,
            "models": catalog.model_count,
            "embedding_model": catalog.embedding_model,
        },
        "sample_counts": {
            "queries": len(results),
            "by_source": {
                source: sum(1 for row in results if row.get("source") == source)
                for source in sorted(sources)
            },
        },
        "metrics": summary,
    }
    if args.compare is not None:
        report["paired"] = paired_baseline(load_jsonl(args.compare), results)
    args.out.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.out / "results.jsonl", results)
    write_json(args.out / "report.json", report)
    if "paired" in report:
        write_json(args.out / "comparison.json", report["paired"])
    report["out"] = str(args.out)
    return report


def main(argv: list[str] | None = None) -> int:
    report = run(argv)
    identity = report["metrics"]["identity"]
    print(
        json.dumps(
            {
                "out": report["out"],
                "queries": report["sample_counts"],
                "catalog_models": report["catalog"]["models"],
                "recall@1": identity["recall@1"],
                "recall@5": identity["recall@5"],
                "recall@10": identity["recall@10"],
                "mrr": identity["mrr"],
                "coverage": identity["coverage"],
                "out_of_catalog": identity["out_of_catalog"],
                "not_run": identity["not_run"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
