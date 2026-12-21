"""Watermark-first identification, then online-filtered recognition fallback."""

from __future__ import annotations

import logging
from typing import Any

from PIL import Image

from embeddings.catalog_index import CatalogIndex
from embeddings.frozen_d import frozen_d_available, search_frozen_d
from embeddings.isolate import CropBox, isolation_applied
from embeddings.match_image import (
    DEFAULT_TOP,
    match_image,
    match_result_to_dict,
)
from embeddings.online_models import load_online_models
from embeddings.relevance import IMAGE_KIND_DELIVERY, IMAGE_KIND_GARBAGE, IMAGE_KIND_ORDER
from embeddings.shop_crop import select_shop_packshot, watermark_target
from embeddings.verifier import build_verifier_request, crop_jpeg_base64, verify_top_value
from embeddings.vision_encoder import VisionEncoder
from embeddings.watermark import WatermarkRead, decode_watermark, min_gap, min_score
from evaluation.image_match import ModelHit

logger = logging.getLogger("embeddings.identify")

DOCUMENT_KINDS = {IMAGE_KIND_ORDER, IMAGE_KIND_DELIVERY, IMAGE_KIND_GARBAGE}


def catalog_codes(catalog: CatalogIndex) -> list[str]:
    codes: list[str] = []
    seen: set[str] = set()
    for row in catalog.rows:
        model = str(row.model).strip()
        if model and model not in seen:
            seen.add(model)
            codes.append(model)
    return codes


def model_id_for(catalog: CatalogIndex, model: str) -> int | None:
    for row in catalog.rows:
        if str(row.model).strip() == model and row.model_id is not None:
            return int(row.model_id)
    return None


def hit_payload(hit: ModelHit) -> dict[str, Any]:
    return {
        "model": hit.model,
        "score": hit.model_score,
        "best_image_type": hit.best_image_type,
        "model_id": hit.model_id,
    }


def online_top10(candidates: list[dict[str, Any]], online: set[str]) -> list[dict[str, Any]]:
    kept: list[dict[str, Any]] = []
    seen: set[str] = set()
    for hit in candidates[:DEFAULT_TOP]:
        model = str(hit.get("model") or "").strip()
        if not model or model in seen or model not in online:
            continue
        seen.add(model)
        kept.append(hit)
    return kept


def watermark_payload(read: WatermarkRead, *, accepted: bool, reason: str, target: str) -> dict[str, Any]:
    return {
        "model": read.model or None,
        "score": round(float(read.score), 4),
        "gap": round(float(read.gap), 4),
        "runner_up": read.runner_up or None,
        "accepted": accepted,
        "reason": reason,
        "target": target,
        "min_score": min_score(),
        "min_gap": min_gap(),
    }


def unknown_payload(
    base: dict[str, Any],
    *,
    watermark: dict[str, Any],
    reason: str,
) -> dict[str, Any]:
    payload = dict(base)
    payload.update(
        {
            "status": "uncertain",
            "match": None,
            "candidates": [],
            "verifier": None,
            "image_kind": "unknown",
            "unknown_fallback": True,
            "watermark": watermark,
        }
    )
    logger.info(
        "watermark fallback unknown score=%s gap=%s reason=%s",
        watermark.get("score"),
        watermark.get("gap"),
        reason,
    )
    return payload


def watermark_match_payload(
    base: dict[str, Any],
    *,
    image: Image.Image,
    catalog: CatalogIndex,
    read: WatermarkRead,
    crop: CropBox,
    watermark: dict[str, Any],
) -> dict[str, Any]:
    match = {
        "model": read.model,
        "score": float(read.score),
        "best_image_type": crop.reason,
        "model_id": model_id_for(catalog, read.model),
    }
    payload = dict(base)
    payload.update(
        {
            "status": "match",
            "match": match,
            "candidates": [match],
            "verifier": None,
            "relevance": "footwear",
            "image_kind": "shoe",
            "unknown_fallback": False,
            "watermark": watermark,
            "preprocessing": {
                "shoe_isolated": isolation_applied(crop, image),
                "crop": crop.as_list(),
                "reason": crop.reason,
                "image_size": [int(image.size[0]), int(image.size[1])],
                "crop_jpeg_base64": crop_jpeg_base64(image, crop),
            },
        }
    )
    return payload


def apply_online_fallback(
    base: dict[str, Any],
    *,
    image: Image.Image,
    catalog: CatalogIndex,
    candidates: list[dict[str, Any]],
    crop: CropBox,
    watermark: dict[str, Any],
    verify_top: int | None,
) -> dict[str, Any]:
    if not candidates:
        return unknown_payload(base, watermark=watermark, reason="no_online_code")
    payload = dict(base)
    footwear = payload.get("relevance") == "footwear"
    kind = str(payload.get("image_kind") or "shoe")
    fallback = bool(payload.get("unknown_fallback") or kind == "unknown")
    verifier = None
    if (footwear or fallback) and candidates:
        verifier = build_verifier_request(
            candidates,
            catalog_rows=list(catalog.rows),
            verify_top=verify_top,
        )
    status = "needs_verification" if candidates else "uncertain"
    payload.update(
        {
            "status": status,
            "match": None,
            "candidates": candidates,
            "verifier": verifier,
            "watermark": watermark,
            "preprocessing": {
                "shoe_isolated": isolation_applied(crop, image),
                "crop": crop.as_list(),
                "reason": crop.reason,
                "image_size": [int(image.size[0]), int(image.size[1])],
                "crop_jpeg_base64": crop_jpeg_base64(image, crop),
            },
        }
    )
    logger.info(
        "watermark fallback recognition score=%s gap=%s kept=%s reason=%s",
        watermark.get("score"),
        watermark.get("gap"),
        len(candidates),
        watermark.get("reason"),
    )
    return payload


def identify_image(
    image: Image.Image,
    encoder: VisionEncoder,
    catalog: CatalogIndex,
    *,
    top: int = DEFAULT_TOP,
    verify_top: int | None = None,
    online_loader=load_online_models,
) -> dict[str, Any]:
    retrieve_top = max(int(top), verify_top_value(verify_top), DEFAULT_TOP)
    result = match_image(image, encoder, catalog, top=retrieve_top)
    base = match_result_to_dict(
        result,
        image_size=image.size,
        image=image,
        catalog=catalog,
        verify_top=verify_top,
    )
    if result.image_kind in DOCUMENT_KINDS:
        return base

    shop = select_shop_packshot(image)
    target_image, target_name = watermark_target(image, shop)
    codes = catalog_codes(catalog)
    read = decode_watermark(target_image, codes, score_cut=min_score(), gap_cut=min_gap())
    online = online_loader()
    reason = read.reason
    accepted = False
    if online is None:
        reason = "online_list_unavailable"
    elif not read.accepted:
        reason = read.reason
    elif read.model not in online:
        reason = "model_offline"
    else:
        accepted = True
        reason = "accepted"
    watermark = watermark_payload(read, accepted=accepted, reason=reason, target=target_name)
    logger.info(
        "watermark score=%.4f gap=%.4f accepted=%s reason=%s model=%s target=%s",
        read.score,
        read.gap,
        accepted,
        reason,
        read.model,
        target_name,
    )

    if accepted:
        if shop.box is not None:
            crop = shop.box
        else:
            width, height = image.size
            crop = CropBox(0, 0, width, height, target_name)
        return watermark_match_payload(
            base,
            image=image,
            catalog=catalog,
            read=read,
            crop=crop,
            watermark=watermark,
        )

    if online is None:
        return unknown_payload(base, watermark=watermark, reason=reason)

    if shop.crop is not None and shop.box is not None:
        if frozen_d_available():
            hits = search_frozen_d(shop.crop, encoder, catalog, top=DEFAULT_TOP)
            ranked = [hit_payload(hit) for hit in hits]
        else:
            vector = encoder.encode_batch([shop.crop])[0]
            ranked = [hit_payload(hit) for hit in catalog.search_models(vector, top=DEFAULT_TOP)]
            watermark = dict(watermark)
            watermark["reason"] = "frozen_d_unavailable"
        filtered = online_top10(ranked, online)
        return apply_online_fallback(
            base,
            image=image,
            catalog=catalog,
            candidates=filtered,
            crop=shop.box,
            watermark=watermark,
            verify_top=verify_top,
        )

    filtered = online_top10(list(base.get("candidates") or []), online)
    crop = result.crop
    return apply_online_fallback(
        base,
        image=image,
        catalog=catalog,
        candidates=filtered,
        crop=crop,
        watermark=watermark,
        verify_top=verify_top,
    )
