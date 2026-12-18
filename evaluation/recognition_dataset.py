"""Evaluation queries for recognition. Does not encode images or change retrieval.

Historical rows keep a verified model id. Shop pages come only from exact SKU
matches on prettyballerinas.co.il. Catalog views of held-out models are
structural and are not identity evidence.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterable
from urllib.parse import urlparse

from embeddings.metric_catalog import DEFAULT_HOLDOUT_FRACTION, choose_held_out
from evaluation.image_match import catalog_image_url
from evaluation.wati_labels import (
    CONFIRMED,
    DELIVERY_NOTICES,
    NOT_SHOES,
    ORDER_SCREENSHOTS,
    UNCERTAIN_LABELS,
    UNLABELED,
)

SHOP_HOSTS = frozenset({"www.prettyballerinas.co.il", "prettyballerinas.co.il"})
VALIDATION_FRACTION = DEFAULT_HOLDOUT_FRACTION
ELIGIBLE_SPLITS = frozenset({"train", "validation", "held_out"})
CATALOG_VIEWS = ("main", "pers", "side")


def dataset_fingerprint(queries: Iterable[dict[str, Any]]) -> str:
    payload = []
    for row in sorted(queries, key=lambda item: str(item.get("query_id") or "")):
        payload.append(
            {
                "query_id": row.get("query_id"),
                "source": row.get("source"),
                "model_id": row.get("model_id"),
                "model": row.get("model"),
                "split": row.get("split"),
                "page_url": row.get("page_url"),
                "unavailable_reason": row.get("unavailable_reason"),
            }
        )
    raw = json.dumps(payload, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def train_pool(manifest: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "model_id": int(row["model_id"]),
            "category": row.get("category"),
            "views": list(row.get("views") or []),
        }
        for row in manifest
        if row.get("split") == "train" and row.get("category") and row.get("views")
    ]


def choose_validation_ids(
    manifest: list[dict[str, Any]],
    *,
    fraction: float = VALIDATION_FRACTION,
    pinned: set[int] | None = None,
) -> set[int]:
    """Model ids drawn from the current training pool. Held-out ids never qualify."""
    held = {int(row["model_id"]) for row in manifest if row.get("split") == "held_out"}
    if pinned is not None:
        train_ids = {int(row["model_id"]) for row in train_pool(manifest)}
        return {int(model_id) for model_id in pinned if int(model_id) in train_ids and int(model_id) not in held}
    return choose_held_out(train_pool(manifest), fraction=fraction) - held


def apply_validation(manifest: list[dict[str, Any]], validation_ids: set[int]) -> list[dict[str, Any]]:
    chosen = {int(model_id) for model_id in validation_ids}
    updated = []
    for row in manifest:
        copied = dict(row)
        copied["views"] = list(row.get("views") or [])
        if copied.get("split") == "train" and int(copied["model_id"]) in chosen:
            copied["split"] = "validation"
        updated.append(copied)
    return updated


def leakage_errors(manifest: list[dict[str, Any]]) -> list[str]:
    """One split per model. Validation and the pinned holdout cannot share a model."""
    errors = []
    seen: dict[int, str] = {}
    for row in manifest:
        model_id = int(row["model_id"])
        split = str(row.get("split") or "")
        previous = seen.get(model_id)
        if previous is None:
            seen[model_id] = split
        elif previous != split:
            errors.append(f"model {model_id} is in {previous} and {split}")
    return errors


def index_models(manifest: list[dict[str, Any]]) -> tuple[dict[str, dict[str, Any]], list[str]]:
    by_model: dict[str, dict[str, Any]] = {}
    ambiguous: list[str] = []
    for row in manifest:
        code = str(row.get("model") or "").strip()
        if not code:
            continue
        if code in by_model:
            ambiguous.append(code)
        by_model[code] = row
    return by_model, sorted(set(ambiguous))


def canonical_shop_url(value: Any) -> str:
    text = str(value or "").strip()
    if not text:
        return ""
    parsed = urlparse(text)
    host = parsed.netloc.lower()
    if parsed.scheme.lower() != "https" or host not in SHOP_HOSTS:
        return ""
    path = parsed.path or "/"
    if len(path) > 1:
        path = path.rstrip("/")
    return f"https://{host}{path}"


def classify_shop_products(model: str, products: list[dict[str, Any]]) -> dict[str, Any]:
    """Keep a page only when one shop URL has this exact model SKU."""
    urls: list[str] = []
    rejected: list[str] = []
    code = str(model or "").strip()
    for product in products:
        if str(product.get("sku") or "").strip() != code:
            continue
        raw = str(product.get("permalink") or "")
        canon = canonical_shop_url(raw)
        if not canon:
            if raw:
                rejected.append(raw)
            continue
        if canon not in urls:
            urls.append(canon)
    if len(urls) == 1:
        return {"model": code, "status": "ready", "page_url": urls[0], "rejected": rejected}
    if not urls:
        reason = "off_site" if rejected else "no_shop_page"
        return {"model": code, "status": "unavailable", "reason": reason, "rejected": rejected}
    return {
        "model": code,
        "status": "ambiguous",
        "reason": "multiple_shop_pages",
        "page_urls": urls,
        "rejected": rejected,
    }


def catalog_overlap(model: str, image_url: str) -> bool:
    url = str(image_url or "").split("?", 1)[0].rstrip("/")
    if not url or not model:
        return False
    for view in CATALOG_VIEWS:
        if url == catalog_image_url(model, view).rstrip("/"):
            return True
    return False


def blocked_reason(event_id: int) -> str | None:
    if event_id in NOT_SHOES:
        return "not_shoes"
    if event_id in ORDER_SCREENSHOTS:
        return "order"
    if event_id in DELIVERY_NOTICES:
        return "delivery"
    if event_id in UNCERTAIN_LABELS:
        return "uncertain"
    if event_id in UNLABELED:
        return "unlabeled"
    return None


def find_event_image(event_id: int, roots: Iterable[Path]) -> dict[str, str] | None:
    names = (f"{event_id}.bin", f"{event_id}.jpg", f"wati_{event_id}.jpg")
    for root in roots:
        for name in names:
            path = root / name
            if not path.is_file():
                continue
            image_url = ""
            meta = root / f"{event_id}.meta.json"
            if meta.is_file():
                try:
                    payload = json.loads(meta.read_text(encoding="utf-8"))
                except json.JSONDecodeError:
                    payload = {}
                image_url = str(payload.get("mediaUrl") or "")
            return {"image_path": str(path), "image_url": image_url}
    return None


def _label_fields(model: str, catalog: dict[str, dict[str, Any]], ambiguous: set[str]) -> dict[str, Any]:
    if model in ambiguous:
        return {
            "model_id": None,
            "split": "unknown",
            "category": None,
            "toe_shape": None,
            "unavailable_reason": "ambiguous_model",
        }
    row = catalog.get(model)
    if row is None:
        return {
            "model_id": None,
            "split": "unknown",
            "category": None,
            "toe_shape": None,
            "unavailable_reason": None,
        }
    return {
        "model_id": int(row["model_id"]),
        "split": row.get("split"),
        "category": row.get("category"),
        "toe_shape": row.get("toe_shape"),
        "unavailable_reason": None,
    }


def historical_queries(
    catalog: dict[str, dict[str, Any]],
    *,
    ambiguous_models: Iterable[str] = (),
    image_roots: Iterable[Path] = (),
    supplied: Iterable[dict[str, Any]] = (),
    confirmed: dict[int, str] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Verified customer images only. A confirmed label wins over a supplied prediction."""
    labels = CONFIRMED if confirmed is None else confirmed
    ambiguous = set(ambiguous_models)
    supplied_by: dict[int, dict[str, Any]] = {}
    for row in supplied:
        try:
            supplied_by[int(row["event_id"])] = row
        except (KeyError, TypeError, ValueError):
            continue
    roots = [Path(path) for path in image_roots]
    queries: list[dict[str, Any]] = []
    dropped: list[dict[str, Any]] = []
    seen: set[int] = set()

    for event_id in sorted(labels):
        seen.add(int(event_id))
        reason = blocked_reason(int(event_id))
        if reason:
            dropped.append({"event_id": int(event_id), "reason": reason})
            continue
        expected = str(labels[int(event_id)])
        source = supplied_by.get(int(event_id)) or {}
        supplied_model = str(source.get("verified_model") or source.get("predicted_model") or "").strip()
        image = find_event_image(int(event_id), roots)
        labels_for = _label_fields(expected, catalog, ambiguous)
        image_url = str((image or {}).get("image_url") or source.get("image_url") or "")
        image_path = (image or {}).get("image_path") or ""
        overlap = catalog_overlap(expected, image_url)
        reason_missing = labels_for["unavailable_reason"]
        if not reason_missing and not image_path and not image_url:
            reason_missing = "missing_image"
        queries.append(
            {
                "query_id": f"historical:{int(event_id)}",
                "source": "historical",
                "event_id": int(event_id),
                "model": expected,
                "model_id": labels_for["model_id"],
                "split": labels_for["split"],
                "category": labels_for["category"],
                "toe_shape": labels_for["toe_shape"],
                "image_path": image_path,
                "image_url": image_url,
                "page_url": "",
                "provenance": "evaluation/wati_labels.py CONFIRMED",
                "verified": True,
                "label_conflict": bool(supplied_model and supplied_model != expected),
                "catalog_overlap": overlap,
                "counts_as_identity": not overlap and not reason_missing,
                "unavailable_reason": reason_missing,
            }
        )

    for event_id, row in sorted(supplied_by.items()):
        if event_id in seen:
            continue
        reason = blocked_reason(event_id)
        verified = str(row.get("verified_model") or "").strip()
        provenance = str(row.get("provenance") or "").strip()
        if reason or not verified or not provenance:
            dropped.append(
                {
                    "event_id": event_id,
                    "reason": reason or ("unverified" if not verified else "missing_provenance"),
                }
            )
            continue
        image = find_event_image(event_id, roots)
        labels_for = _label_fields(verified, catalog, ambiguous)
        image_url = str((image or {}).get("image_url") or row.get("image_url") or "")
        image_path = (image or {}).get("image_path") or ""
        overlap = catalog_overlap(verified, image_url)
        reason_missing = labels_for["unavailable_reason"]
        if not reason_missing and not image_path and not image_url:
            reason_missing = "missing_image"
        queries.append(
            {
                "query_id": f"historical:{event_id}",
                "source": "historical",
                "event_id": event_id,
                "model": verified,
                "model_id": labels_for["model_id"],
                "split": labels_for["split"],
                "category": labels_for["category"],
                "toe_shape": labels_for["toe_shape"],
                "image_path": image_path,
                "image_url": image_url,
                "page_url": "",
                "provenance": provenance,
                "verified": True,
                "label_conflict": False,
                "catalog_overlap": overlap,
                "counts_as_identity": not overlap and not reason_missing,
                "unavailable_reason": reason_missing,
            }
        )
    return queries, dropped


def screenshot_queries(
    manifest: list[dict[str, Any]],
    pages: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    queries = []
    for row in manifest:
        if row.get("split") not in ELIGIBLE_SPLITS:
            continue
        code = str(row.get("model") or "")
        page = pages.get(code) or {"status": "unavailable", "reason": "no_shop_page"}
        ready = page.get("status") == "ready"
        reason = None if ready else str(page.get("reason") or "no_shop_page")
        queries.append(
            {
                "query_id": f"screenshot:{int(row['model_id'])}",
                "source": "screenshot",
                "event_id": None,
                "model": code,
                "model_id": int(row["model_id"]),
                "split": row.get("split"),
                "category": row.get("category"),
                "toe_shape": row.get("toe_shape"),
                "image_path": "",
                "image_url": "",
                "page_url": page.get("page_url") or "",
                "provenance": "prettyballerinas.co.il exact sku",
                "verified": True,
                "label_conflict": False,
                "catalog_overlap": False,
                "counts_as_identity": ready,
                "unavailable_reason": reason,
            }
        )
    return queries


def catalog_queries(manifest: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Held-out packshots for structural checks. They are not identity queries."""
    queries = []
    for row in manifest:
        if row.get("split") != "held_out":
            continue
        for view in row.get("views") or []:
            if view not in CATALOG_VIEWS:
                continue
            url = catalog_image_url(str(row.get("model") or ""), str(view))
            queries.append(
                {
                    "query_id": f"catalog:{int(row['model_id'])}:{view}",
                    "source": "catalog",
                    "event_id": None,
                    "model": row.get("model") or "",
                    "model_id": int(row["model_id"]),
                    "split": "held_out",
                    "category": row.get("category"),
                    "toe_shape": row.get("toe_shape"),
                    "view": view,
                    "image_path": "",
                    "image_url": url,
                    "page_url": "",
                    "provenance": "catalog packshot",
                    "verified": True,
                    "label_conflict": False,
                    "catalog_overlap": True,
                    "counts_as_identity": False,
                    "unavailable_reason": None,
                }
            )
    return queries
