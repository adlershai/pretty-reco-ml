"""Model-level toe shape for later triplet training.

Labels are round, square, or pointed. NULL means unclassified. This module
does not change image matching, SigLIP, the identity verifier, or the sales model.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from typing import Any, Callable

TOE_SHAPES = frozenset({"round", "square", "pointed"})
DEFAULT_TOE_SHAPE_MODEL = "gpt-6.1-terra"
DEFAULT_REASONING_EFFORT = "none"
DEFAULT_IMAGE_DETAIL = "high"
# Standard gpt-6.1-terra rates, USD per token. Reasoning tokens are included in output.
TERRA_INPUT_USD_PER_TOKEN = 1.0 / 1_000_000
TERRA_CACHED_INPUT_USD_PER_TOKEN = 0.05 / 1_000_000
TERRA_OUTPUT_USD_PER_TOKEN = 5.0 / 1_000_000
IMAGE_BASE = "https://media.adler.co.il/app/products"
VIEW_SUFFIX = {"main": ".jpg", "pers": "_pers.jpg", "side": "_side.jpg"}

PROMPT = (
    "Classify the toe shape of this shoe from the catalog photos. "
    "Judge only the toe geometry. Ignore color, material, decoration, and category. "
    "Use round, square, or pointed when the toe is clearly one of those. "
    "If the toe is hidden, cropped, or not confidently distinguishable, "
    "set toe_shape to null and confident to false. Do not guess."
)

RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "toe_shape": {
            "anyOf": [
                {"type": "string", "enum": ["round", "square", "pointed"]},
                {"type": "null"},
            ]
        },
        "confident": {"type": "boolean"},
    },
    "required": ["toe_shape", "confident"],
    "additionalProperties": False,
}


@dataclass(frozen=True)
class ToeShapeSettings:
    model: str
    reasoning_effort: str
    image_detail: str


def toe_shape_settings() -> ToeShapeSettings:
    """Read the classifier model from the environment. The identity verifier is separate."""
    model = os.environ.get("TOE_SHAPE_MODEL", DEFAULT_TOE_SHAPE_MODEL).strip()
    effort = os.environ.get("TOE_SHAPE_REASONING_EFFORT", DEFAULT_REASONING_EFFORT).strip()
    detail = os.environ.get("TOE_SHAPE_IMAGE_DETAIL", DEFAULT_IMAGE_DETAIL).strip()
    return ToeShapeSettings(
        model=model or DEFAULT_TOE_SHAPE_MODEL,
        reasoning_effort=effort or DEFAULT_REASONING_EFFORT,
        image_detail=detail or DEFAULT_IMAGE_DETAIL,
    )


def canonical_toe_shape(raw: Any) -> str | None:
    """Return one of the three labels, or None for empty, uncertain, or unknown."""
    if raw is None:
        return None
    text = str(raw).strip().lower()
    if text in {"", "null", "none", "uncertain", "unknown"}:
        return None
    return text if text in TOE_SHAPES else None


def reachable_urls(
    urls: dict[str, str],
    head: Callable[..., Any] | None = None,
) -> dict[str, str]:
    """Keep catalog URLs that still return the image. Do not resize the file."""
    import requests

    request_head = head or requests.head
    kept: dict[str, str] = {}
    for view, url in urls.items():
        try:
            response = request_head(url, timeout=20, allow_redirects=True)
        except Exception:
            continue
        if getattr(response, "status_code", None) == 200:
            kept[view] = url
    return kept


def packshot_urls(model: str, views: list[str]) -> dict[str, str]:
    """Catalog URLs for the views that already have an embedding."""
    code = str(model or "").strip()
    token = code.replace(".", "_") if "." in code else code
    urls: dict[str, str] = {}
    for view in views:
        suffix = VIEW_SUFFIX.get(view)
        if suffix and token:
            urls[view] = f"{IMAGE_BASE}/{token}{suffix}"
    return urls


def image_fingerprint(view_hashes: list[tuple[str, str]]) -> str:
    """Stable hash of the view hashes used for one classification."""
    lines = [
        f"{view}:{digest}"
        for view, digest in sorted(view_hashes)
        if view in VIEW_SUFFIX and digest
    ]
    return hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()


def classification_action(
    *,
    stored_source: Any,
    stored_hash: Any,
    fingerprint: str,
    reclassify: bool = False,
    override_manual: bool = False,
) -> str:
    """skip_manual, skip_unchanged, or classify."""
    source = str(stored_source or "").strip().lower()
    current = str(stored_hash or "").strip()
    if source == "manual" and not override_manual:
        return "skip_manual"
    if current and current == fingerprint and not reclassify:
        return "skip_unchanged"
    return "classify"


def parse_classification(payload: Any) -> str | None:
    """Validated label. Uncertain, missing, or invalid answers stay NULL."""
    if isinstance(payload, str):
        try:
            payload = json.loads(payload)
        except json.JSONDecodeError:
            return None
    if not isinstance(payload, dict):
        return None
    if payload.get("confident") is False:
        return None
    return canonical_toe_shape(payload.get("toe_shape"))


def build_vision_request(
    model: str,
    urls: dict[str, str],
    *,
    settings: ToeShapeSettings | None = None,
) -> dict[str, Any]:
    """One request. Image URLs are the stored catalog files, not resized copies."""
    chosen = settings or toe_shape_settings()
    content: list[dict[str, str]] = [
        {"type": "input_text", "text": f"Model {model}. {PROMPT}"}
    ]
    for view in ("main", "pers", "side"):
        url = urls.get(view)
        if not url:
            continue
        content.append({"type": "input_text", "text": f"{view} view"})
        content.append(
            {
                "type": "input_image",
                "image_url": url,
                "detail": chosen.image_detail,
            }
        )
    return {
        "model": chosen.model,
        "reasoning": {"effort": chosen.reasoning_effort},
        "input": [{"role": "user", "content": content}],
        "max_output_tokens": 200,
        "text": {
            "format": {
                "type": "json_schema",
                "name": "toe_shape",
                "strict": True,
                "schema": RESPONSE_SCHEMA,
            }
        },
    }


def extract_response_text(output: Any) -> str:
    if output is None:
        return ""
    if isinstance(output, str):
        return output
    if isinstance(output, dict):
        for key in ("text", "output_text"):
            if isinstance(output.get(key), str):
                return str(output[key])
    if isinstance(output, list):
        parts: list[str] = []
        for item in output:
            if not isinstance(item, dict):
                continue
            content = item.get("content")
            if not isinstance(content, list):
                continue
            for piece in content:
                if isinstance(piece, dict) and isinstance(piece.get("text"), str):
                    parts.append(piece["text"])
        return "".join(parts)
    return ""


@dataclass(frozen=True)
class ToeShapeCall:
    label: str | None
    model: str
    input_tokens: int
    output_tokens: int
    reasoning_tokens: int | None
    cached_input_tokens: int
    estimated_cost_usd: float | None


def estimate_cost_usd(
    *,
    model: str,
    input_tokens: int,
    output_tokens: int,
    cached_input_tokens: int = 0,
) -> float | None:
    """Standard-rate estimate. Unknown model IDs stay unpriced."""
    if model != DEFAULT_TOE_SHAPE_MODEL:
        return None
    uncached = max(int(input_tokens) - int(cached_input_tokens), 0)
    return round(
        uncached * TERRA_INPUT_USD_PER_TOKEN
        + int(cached_input_tokens) * TERRA_CACHED_INPUT_USD_PER_TOKEN
        + int(output_tokens) * TERRA_OUTPUT_USD_PER_TOKEN,
        8,
    )


def usage_from_response(body: Any, *, requested_model: str) -> ToeShapeCall:
    usage = body.get("usage") if isinstance(body, dict) else None
    usage = usage if isinstance(usage, dict) else {}
    output_details = usage.get("output_tokens_details")
    input_details = usage.get("input_tokens_details")
    reasoning = None
    if isinstance(output_details, dict) and output_details.get("reasoning_tokens") is not None:
        reasoning = int(output_details["reasoning_tokens"])
    cached = 0
    if isinstance(input_details, dict) and input_details.get("cached_tokens") is not None:
        cached = int(input_details["cached_tokens"])
    model = str((body or {}).get("model") or requested_model) if isinstance(body, dict) else requested_model
    input_tokens = int(usage.get("input_tokens") or 0)
    output_tokens = int(usage.get("output_tokens") or 0)
    output = body.get("output") if isinstance(body, dict) and "output" in body else body
    label = parse_classification(extract_response_text(output) or output)
    return ToeShapeCall(
        label=label,
        model=model,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        reasoning_tokens=reasoning,
        cached_input_tokens=cached,
        estimated_cost_usd=estimate_cost_usd(
            model=model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cached_input_tokens=cached,
        ),
    )


def classify_views(
    model: str,
    urls: dict[str, str],
    complete: Callable[[dict[str, Any]], Any],
    *,
    settings: ToeShapeSettings | None = None,
) -> ToeShapeCall:
    """One structured request for every available view."""
    chosen = settings or toe_shape_settings()
    if not urls:
        return ToeShapeCall(
            label=None,
            model=chosen.model,
            input_tokens=0,
            output_tokens=0,
            reasoning_tokens=None,
            cached_input_tokens=0,
            estimated_cost_usd=0.0 if chosen.model == DEFAULT_TOE_SHAPE_MODEL else None,
        )
    request = build_vision_request(model, urls, settings=chosen)
    return usage_from_response(complete(request), requested_model=chosen.model)


def representative_models(rows: list[dict[str, Any]], *, limit: int = 100) -> list[dict[str, Any]]:
    """Spread a batch across footwear categories. Girls and Accessories stay out."""
    from embeddings.metric_catalog import NON_TRAINING_CATEGORIES

    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        category = row.get("category")
        if not category or category in NON_TRAINING_CATEGORIES:
            continue
        grouped.setdefault(str(category), []).append(row)
    for bucket in grouped.values():
        bucket.sort(key=lambda item: int(item["model_id"]))
    order = sorted(grouped)
    picked: list[dict[str, Any]] = []
    cursor = 0
    while len(picked) < limit and any(grouped.values()):
        category = order[cursor % len(order)]
        cursor += 1
        bucket = grouped[category]
        if not bucket:
            continue
        picked.append(bucket.pop(0))
    return picked
