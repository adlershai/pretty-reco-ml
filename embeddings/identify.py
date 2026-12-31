"""Watermark-first identification, then online-filtered recognition fallback."""

from __future__ import annotations

import logging
from dataclasses import replace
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
from embeddings.shop_crop import pink_packshot_crop, select_shop_packshot, watermark_target
from embeddings.verifier import build_verifier_request, crop_jpeg_base64, verify_top_value
from embeddings.vision_encoder import VisionEncoder
from embeddings.watermark import (
    WatermarkRead,
    decode_watermark,
    min_char_gap,
    min_gap,
    min_score,
    stamp_text,
)
from embeddings.image_match import ModelHit
from watermark_v2.config import CYCLE1
from watermark_v2.detect import decode as decode_v2
from watermark_v2.detect import make_codebook

logger = logging.getLogger("embeddings.identify")
_V2_BOOKS: dict[tuple[int, ...], Any] = {}


def v2_codebook(catalog: CatalogIndex):
    """Full-catalog V2 codebook. Model ids outside the 14-bit range are left out, never truncated."""
    ids = tuple(sorted({int(row.model_id) for row in catalog.rows if row.model_id is not None}))
    book = _V2_BOOKS.get(ids)
    if book is None:
        dropped = [i for i in ids if i > 16383 or i < 0]
        if dropped:
            logger.warning("watermark v2 skipped %s model ids outside 0..16383: %s", len(dropped), dropped[:10])
        book = make_codebook(ids, CYCLE1)
        _V2_BOOKS.clear()
        _V2_BOOKS[ids] = book
    return book


def codes_for_id(catalog: CatalogIndex, model_id: int) -> list[str]:
    codes: list[str] = []
    for row in catalog.rows:
        model = str(row.model).strip()
        if row.model_id is not None and int(row.model_id) == model_id and model and model not in codes:
            codes.append(model)
    return codes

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
        "char_gap": None if read.char_gap is None else round(float(read.char_gap), 4),
        "runner_up": read.runner_up or None,
        "accepted": accepted,
        "reason": reason,
        "target": target,
        "min_score": min_score(),
        "min_gap": min_gap(),
        "min_char_gap": min_char_gap(),
    }


def _decode(image: Image.Image, codes: list[str]) -> WatermarkRead:
    return decode_watermark(
        image, codes, score_cut=min_score(), gap_cut=min_gap(), char_cut=min_char_gap()
    )


def resolve_stamp_identity(
    read: WatermarkRead, catalog: CatalogIndex, codes: list[str], online: set[str]
) -> WatermarkRead:
    """Resolve dot and underscore spellings that share one stamp.

    Spellings map to each other only when they share a model_id. Distinct
    identities cannot be told apart from the stamp, so the read is rejected.
    """
    if not read.accepted:
        return read
    text = stamp_text(read.model)
    spellings = [code for code in codes if stamp_text(code) == text]
    if len(spellings) < 2:
        return read
    ids = {model_id_for(catalog, code) for code in spellings}
    if None in ids or len(ids) > 1:
        return replace(read, accepted=False, reason="ambiguous_stamp")
    if read.model in online:
        return read
    for code in spellings:
        if code in online:
            return replace(read, model=code)
    return read


def _same_crop(first: Image.Image, second: Image.Image) -> bool:
    return first.size == second.size and first.convert("RGB").tobytes() == second.convert("RGB").tobytes()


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
        "watermark fallback unknown version=%s score=%s gap=%s reason=%s",
        watermark.get("version"),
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
        "watermark fallback recognition version=%s score=%s gap=%s kept=%s reason=%s",
        watermark.get("version"),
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
    online = online_loader()

    # V2 first. A V2 image never falls through to V1.
    v2 = decode_v2(image, v2_codebook(catalog), CYCLE1)
    if v2.present:
        v2_codes = codes_for_id(catalog, v2.model_id) if v2.model_id is not None else []
        live = [code for code in v2_codes if online is not None and code in online]
        if online is None:
            v2_reason = "online_list_unavailable"
        elif not v2.accepted:
            v2_reason = v2.reason
        elif not v2_codes:
            v2_reason = "unknown_identity"
        elif not live:
            v2_reason = "model_offline"
        else:
            v2_reason = "accepted"
        v2_model = live[0] if v2_reason == "accepted" else (v2_codes[0] if v2_codes else None)
        watermark = {
            "version": "v2",
            "model": v2_model,
            "model_id": v2.model_id,
            "score": round(float(v2.score), 4),
            "z": round(float(v2.z), 2),
            "margin": round(float(v2.margin), 4),
            "accepted": v2_reason == "accepted",
            "reason": v2_reason,
            "target": "full",
        }
        logger.info(
            "watermark version=v2 model=%s model_id=%s z=%.2f score=%.4f accepted=%s reason=%s",
            v2_model,
            v2.model_id,
            v2.z,
            v2.score,
            watermark["accepted"],
            v2_reason,
        )
        if v2_reason == "accepted":
            read = WatermarkRead(v2_model, float(v2.score), 0.0, "", True, "accepted")
            width, height = image.size
            return watermark_match_payload(
                base,
                image=image,
                catalog=catalog,
                read=read,
                crop=CropBox(0, 0, width, height, "watermark_v2"),
                watermark=watermark,
            )
        if online is None:
            return unknown_payload(base, watermark=watermark, reason=v2_reason)
        return _recognition_fallback(
            base, image=image, catalog=catalog, encoder=encoder, result=result, shop=shop,
            pink_crop=None, pink_box=None, target_name="", online=online, watermark=watermark,
            verify_top=verify_top,
        )

    read = _decode(target_image, codes)
    pink_crop = None
    pink_box = None
    if not read.accepted:
        pink = pink_packshot_crop(image)
        if pink is not None and not _same_crop(target_image, pink[0]):
            pink_crop, pink_box = pink
            pink_read = _decode(pink_crop, codes)
            logger.info(
                "watermark pink retry score=%.4f gap=%.4f accepted=%s reason=%s model=%s",
                pink_read.score,
                pink_read.gap,
                pink_read.accepted,
                pink_read.reason,
                pink_read.model,
            )
            if pink_read.accepted or pink_read.score > read.score:
                read = pink_read
                target_name = "pink_hero"
    if online is not None:
        read = resolve_stamp_identity(read, catalog, codes, online)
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
    watermark["version"] = "v1" if read.accepted or read.score >= min_score() else "none"
    logger.info(
        "watermark version=%s score=%.4f gap=%.4f char_gap=%s accepted=%s reason=%s model=%s target=%s",
        watermark["version"],
        read.score,
        read.gap,
        None if read.char_gap is None else round(read.char_gap, 4),
        accepted,
        reason,
        read.model,
        target_name,
    )

    if accepted:
        if target_name == "pink_hero" and pink_box is not None:
            crop = pink_box
        elif shop.box is not None:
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

    return _recognition_fallback(
        base, image=image, catalog=catalog, encoder=encoder, result=result, shop=shop,
        pink_crop=pink_crop, pink_box=pink_box, target_name=target_name, online=online,
        watermark=watermark, verify_top=verify_top,
    )


def _recognition_fallback(
    base: dict[str, Any],
    *,
    image: Image.Image,
    catalog: CatalogIndex,
    encoder: VisionEncoder,
    result,
    shop,
    pink_crop,
    pink_box,
    target_name: str,
    online: set[str],
    watermark: dict[str, Any],
    verify_top: int | None,
) -> dict[str, Any]:
    if target_name == "pink_hero" and pink_crop is not None and pink_box is not None:
        fallback_crop, fallback_box = pink_crop, pink_box
    else:
        fallback_crop = shop.crop if shop.crop is not None else pink_crop
        fallback_box = shop.box if shop.box is not None else pink_box
    if fallback_crop is not None and fallback_box is not None:
        if frozen_d_available():
            hits = search_frozen_d(fallback_crop, encoder, catalog, top=DEFAULT_TOP)
            ranked = [hit_payload(hit) for hit in hits]
        else:
            vector = encoder.encode_batch([fallback_crop])[0]
            ranked = [hit_payload(hit) for hit in catalog.search_models(vector, top=DEFAULT_TOP)]
            watermark = dict(watermark)
            watermark["reason"] = "frozen_d_unavailable"
        filtered = online_top10(ranked, online)
        return apply_online_fallback(
            base,
            image=image,
            catalog=catalog,
            candidates=filtered,
            crop=fallback_box,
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
