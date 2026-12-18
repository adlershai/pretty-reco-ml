"""Backfill detail-view SigLIP rows. Does not rewrite main, perspective, or side.

A model with no detail photo is recorded as missing. A second run skips models
that already have a det row for the frozen encoder.

Usage:
    python -m embeddings.backfill_detail
    python -m embeddings.backfill_detail --dry-run --limit 20
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import requests

from data.config import LOCAL_ROOT, load_dotenv
from data.db_client import DbApiClient
from data.prepare_metric_catalog import load_embedding_keys
from embeddings.catalog_index import load_models_by_id
from embeddings.catalog_integrity import write_embedding
from embeddings.vision_encoder import SIGLIP_MODEL_ID, VisionEncoder
from embeddings.worker import configure_logging, decode_image, download_image_bytes, sha256_hex
from evaluation.image_match import CatalogImage, catalog_image_url

BATCH = 12
REPORT_DIR = LOCAL_ROOT / "outputs" / "recognition_eval" / "det_backfill"


def detail_urls(model: str) -> list[str]:
    """Listed spelling first. A dotted code also tries the underscore filename."""
    code = str(model or "").strip()
    urls = [catalog_image_url(code, "det")]
    if "." in code:
        alt = catalog_image_url(code.replace(".", "_"), "det")
        if alt not in urls:
            urls.append(alt)
    return urls


REFRESH_RETRY = "python -m embeddings.backfill_detail --refresh-only"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Backfill detail-view catalog embeddings")
    parser.add_argument("--dry-run", action="store_true", help="Download and classify, do not encode or write")
    parser.add_argument("--limit", type=int, default=0, help="Max models to consider after the already-stored skip")
    parser.add_argument("--models", default="", help="Comma-separated model codes")
    parser.add_argument("--no-refresh", action="store_true", help="Do not ask the live catalog to reload")
    parser.add_argument("--refresh-only", action="store_true", help="Reload the live catalog and do not encode")
    return parser.parse_args(argv)


def failure_row(model_id: int, code: str, item: dict[str, Any], stage: str, exc: BaseException) -> dict[str, Any]:
    return {
        "model_id": model_id,
        "model": code,
        "url": item.get("url"),
        "stage": stage,
        "error": str(exc),
    }


def persist_detail_batch(
    batch: list[tuple[int, str, dict[str, Any]]],
    *,
    encoder: Any,
    write: Any,
    decode: Any = decode_image,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Encode and write one batch. A bad image is recorded; the rest are kept."""
    written: list[dict[str, Any]] = []
    failed: list[dict[str, Any]] = []
    images = []
    ready: list[tuple[int, str, dict[str, Any]]] = []
    for model_id, code, item in batch:
        try:
            images.append(decode(item["bytes"]))
            ready.append((model_id, code, item))
        except Exception as exc:
            failed.append(failure_row(model_id, code, item, "decode", exc))
    if not ready:
        return written, failed
    try:
        vectors = list(encoder.encode_batch(images))
        if len(vectors) != len(ready):
            raise RuntimeError(f"encoder returned {len(vectors)} vectors for {len(ready)} images")
        encoded = list(zip(ready, vectors, strict=True))
    except Exception:
        encoded = []
        for image, (model_id, code, item) in zip(images, ready, strict=True):
            try:
                encoded.append(((model_id, code, item), encoder.encode(image)))
            except Exception as exc:
                failed.append(failure_row(model_id, code, item, "encode", exc))
    for (model_id, code, item), vector in encoded:
        try:
            write(model_id, code, item, vector)
        except Exception as exc:
            failed.append(failure_row(model_id, code, item, "write", exc))
            continue
        written.append(
            {
                "model_id": model_id,
                "model": code,
                "url": item["url"],
                "alias": item["alias"],
                "sha256": item["sha256"],
            }
        )
    return written, failed


def refresh_failed(refresh: dict[str, Any]) -> bool:
    """True when a requested catalog reload did not succeed."""
    if refresh.get("skipped"):
        return str(refresh.get("reason") or "") == "RECO_API_KEY is unset"
    if refresh.get("error"):
        return True
    status = refresh.get("status_code")
    if not isinstance(status, int) or status >= 400:
        return True
    body = refresh.get("body")
    if isinstance(body, dict) and (body.get("ok") is False or body.get("error")):
        return True
    return False


def fetch_detail(model: str, session: requests.Session) -> dict[str, Any]:
    """Return saved bytes, or a missing/failed record. Does not encode."""
    attempts = []
    for url in detail_urls(model):
        try:
            data = download_image_bytes(url, session)
        except FileNotFoundError:
            attempts.append({"url": url, "status": "missing"})
            continue
        except Exception as exc:
            return {
                "model": model,
                "status": "failed",
                "error": str(exc),
                "url": url,
                "attempts": attempts,
            }
        return {
            "model": model,
            "status": "found",
            "url": url,
            "alias": url != detail_urls(model)[0],
            "sha256": sha256_hex(data),
            "bytes": data,
        }
    return {"model": model, "status": "missing", "attempts": attempts}


def refresh_live_catalog() -> dict[str, Any]:
    load_dotenv()
    import os

    key = os.environ.get("RECO_API_KEY", "").strip()
    if not key:
        return {"skipped": True, "reason": "RECO_API_KEY is unset"}
    response = requests.post(
        "https://ai.adler-backend.com/catalog/refresh",
        headers={"X-API-Key": key},
        timeout=180,
    )
    try:
        body = response.json()
    except Exception:
        body = {"text": response.text[:300]}
    return {"status_code": response.status_code, "body": body}


def run(argv: list[str] | None = None) -> dict[str, Any]:
    args = parse_args(argv)
    configure_logging()
    load_dotenv()
    if args.refresh_only:
        return _finish(args, _refresh_report(args))
    client = DbApiClient()
    models_by_id = load_models_by_id(client)
    wanted = {item.strip() for item in str(args.models or "").split(",") if item.strip()}
    pairs = [(model_id, code) for model_id, code in models_by_id.items() if not wanted or code in wanted]
    pairs.sort(key=lambda item: item[0])
    stored = {
        model_id
        for model_id, view in load_embedding_keys(client, [model_id for model_id, _code in pairs])
        if view == "det"
    }
    pending = [(model_id, code) for model_id, code in pairs if model_id not in stored]
    if args.limit > 0:
        pending = pending[: args.limit]

    session = requests.Session()
    encoder: VisionEncoder | None = None
    found_batch: list[tuple[int, str, dict[str, Any]]] = []
    written: list[dict[str, Any]] = []
    missing: list[dict[str, Any]] = []
    failed: list[dict[str, Any]] = []

    def flush() -> None:
        nonlocal encoder
        if not found_batch:
            return
        if args.dry_run:
            for model_id, code, item in found_batch:
                written.append(
                    {
                        "model_id": model_id,
                        "model": code,
                        "url": item["url"],
                        "alias": item["alias"],
                        "sha256": item["sha256"],
                        "dry_run": True,
                    }
                )
            found_batch.clear()
            return
        if encoder is None:
            encoder = VisionEncoder()
        pending = list(found_batch)
        found_batch.clear()

        def write(model_id: int, code: str, item: dict[str, Any], vector: Any) -> None:
            row = CatalogImage(
                model=code,
                image_type="det",
                embedding=vector,
                model_id=model_id,
                embedding_model=SIGLIP_MODEL_ID,
                embedding_dimension=int(vector.shape[0]),
                image_hash=item["sha256"],
                source_url=item["url"],
            )
            write_embedding(client, row, vector, item["sha256"])

        try:
            wrote, problems = persist_detail_batch(pending, encoder=encoder, write=write)
        except Exception as exc:
            for model_id, code, item in pending:
                failed.append(failure_row(model_id, code, item, "batch", exc))
            return
        written.extend(wrote)
        failed.extend(problems)

    for index, (model_id, code) in enumerate(pending, start=1):
        item = fetch_detail(code, session)
        item["model_id"] = model_id
        if item["status"] == "found":
            found_batch.append((model_id, code, item))
            if len(found_batch) >= BATCH:
                flush()
        elif item["status"] == "missing":
            missing.append({"model_id": model_id, "model": code, "attempts": item["attempts"]})
        else:
            failed.append({"model_id": model_id, "model": code, "error": item.get("error"), "url": item.get("url")})
        if index == len(pending) or index % 50 == 0:
            print(
                f"detail {index}/{len(pending)} written {len(written) + len(found_batch)} "
                f"missing {len(missing)} failed {len(failed)}",
                flush=True,
            )
    flush()

    refresh = {"skipped": True, "reason": "no writes"}
    if written and not args.dry_run and not args.no_refresh:
        refresh = _request_refresh()

    report = {
        "models": len(pairs),
        "already_stored": len(stored),
        "considered": len(pending),
        "written": len(written),
        "missing": len(missing),
        "failed": len(failed),
        "alias_used": sum(1 for row in written if row.get("alias")),
        "dry_run": bool(args.dry_run),
        "production_views_rewritten": ["det"] if written and not args.dry_run else [],
        "main_pers_side_rewritten": False,
        "refresh": refresh,
        "failed_rows": failed,
        "missing_rows": missing,
        "written_rows": written,
    }
    return _finish(args, report)


def _request_refresh() -> dict[str, Any]:
    try:
        refresh = refresh_live_catalog()
    except Exception as exc:
        refresh = {"skipped": False, "error": str(exc)}
    if refresh_failed(refresh):
        refresh = {**refresh, "retry": REFRESH_RETRY}
    return refresh


def _refresh_report(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "models": 0,
        "already_stored": 0,
        "considered": 0,
        "written": 0,
        "missing": 0,
        "failed": 0,
        "alias_used": 0,
        "dry_run": False,
        "production_views_rewritten": [],
        "main_pers_side_rewritten": False,
        "refresh": _request_refresh(),
        "failed_rows": [],
    }


def _finish(args: argparse.Namespace, report: dict[str, Any]) -> dict[str, Any]:
    missing_rows = report.pop("missing_rows", None)
    written_rows = report.pop("written_rows", None)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (REPORT_DIR / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if not args.refresh_only:
        (REPORT_DIR / "missing.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in (missing_rows or [])),
            encoding="utf-8",
        )
        (REPORT_DIR / "written.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in (written_rows or [])),
            encoding="utf-8",
        )
    report["out"] = str(REPORT_DIR)
    return report


def main(argv: list[str] | None = None) -> int:
    report = run(argv)
    print(
        json.dumps(
            {
                "out": report["out"],
                "considered": report["considered"],
                "already_stored": report["already_stored"],
                "written": report["written"],
                "missing": report["missing"],
                "failed": report["failed"],
                "alias_used": report["alias_used"],
                "dry_run": report["dry_run"],
                "refresh": report["refresh"],
            },
            indent=2,
        )
    )
    if refresh_failed(report["refresh"]):
        print("Catalog refresh did not succeed. Stored detail rows are kept.")
        print(f"Retry the reload with: {REFRESH_RETRY}")
        return 1
    return 1 if report["failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
