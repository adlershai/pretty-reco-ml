"""Model-level toe shape for later triplet training.

Labels are round, square, or pointed. NULL means unclassified. This module
does not change image matching, SigLIP, the identity verifier, or the sales model.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Callable

TOE_SHAPES = frozenset({"round", "square", "pointed"})
TOE_SHAPE_MODEL = "gpt-4.1"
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


def canonical_toe_shape(raw: Any) -> str | None:
    """Return one of the three labels, or None for empty, uncertain, or unknown."""
    if raw is None:
        return None
    text = str(raw).strip().lower()
    if text in {"", "null", "none", "uncertain", "unknown"}:
        return None
    return text if text in TOE_SHAPES else None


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


def build_vision_request(model: str, urls: dict[str, str]) -> dict[str, Any]:
    content: list[dict[str, str]] = [
        {"type": "input_text", "text": f"Model {model}. {PROMPT}"}
    ]
    for view in ("main", "pers", "side"):
        url = urls.get(view)
        if not url:
            continue
        content.append({"type": "input_text", "text": f"{view} view"})
        content.append({"type": "input_image", "image_url": url})
    return {
        "model": TOE_SHAPE_MODEL,
        "input": [{"role": "user", "content": content}],
        "max_output_tokens": 200,
        "text": {
            "format": {
                "type": "json_schema",
                "name": "toe_shape",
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


def classify_views(
    model: str,
    urls: dict[str, str],
    complete: Callable[[dict[str, Any]], Any],
) -> str | None:
    """One structured request for every available view. Returns a label or None."""
    if not urls:
        return None
    output = complete(build_vision_request(model, urls))
    return parse_classification(extract_response_text(output) or output)
