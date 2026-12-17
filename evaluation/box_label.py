"""Box/label SKU extraction for the issue #3 routing experiment.

Uses the existing Tesseract path in embeddings.order_extract.ocr_image_text.
No new OCR dependency.
"""

from __future__ import annotations

import re
import shutil
from typing import Iterable

from PIL import Image, ImageOps

from embeddings.order_extract import ocr_image_text
from evaluation.retrieval_cases import is_confirmed_sku, normalize_model_key

TOKEN_RE = re.compile(r"(?<![A-Z0-9])(\d{4,6}[._][A-Z0-9]{1,8})(?![A-Z0-9])", re.IGNORECASE)


def extract_sku_tokens(text: str) -> list[str]:
    found: list[str] = []
    seen: set[str] = set()
    for match in TOKEN_RE.finditer(str(text or "")):
        token = match.group(1).strip()
        if token.upper() in seen:
            continue
        seen.add(token.upper())
        found.append(token)
    return found


def _prefix_size_match(token: str, model: str) -> bool:
    needle = normalize_model_key(token)
    prefix = normalize_model_key(model)
    if not prefix or not needle.startswith(prefix):
        return False
    remainder = needle[len(prefix) :]
    return bool(remainder) and remainder.isdigit()


def catalog_hits_for_token(token: str, catalog_models: Iterable[str]) -> list[str]:
    models = [str(item) for item in catalog_models if str(item).strip()]
    hits: list[str] = []
    seen: set[str] = set()

    def add(model: str) -> None:
        if model not in seen:
            seen.add(model)
            hits.append(model)

    if token in models:
        add(token)
    needle = normalize_model_key(token)
    for model in models:
        if normalize_model_key(model) == needle:
            add(model)
    if not hits:
        for model in models:
            if _prefix_size_match(token, model):
                add(model)
    return hits


def resolve_catalog_sku(tokens: Iterable[str], catalog_models: Iterable[str]) -> dict[str, object]:
    models = list(catalog_models)
    exact: list[str] = []
    normalized: list[str] = []
    mapped: dict[str, list[str]] = {}
    for token in tokens:
        hits = catalog_hits_for_token(token, models)
        mapped[token] = hits
        if token in models:
            exact.append(token)
        normalized.extend(hits)
    unique_exact = list(dict.fromkeys(exact))
    unique_all = list(dict.fromkeys(normalized))
    if len(unique_exact) == 1:
        chosen = unique_exact[0]
        status = "match"
    elif len(unique_all) == 1:
        chosen = unique_all[0]
        status = "match"
    elif unique_all:
        chosen = None
        status = "abstain_ambiguous"
    else:
        chosen = None
        status = "abstain_none"
    return {
        "tokens": list(tokens),
        "mapped": mapped,
        "status": status,
        "sku": chosen,
    }


def ocr_box_image(image: Image.Image) -> str:
    rgb = image.convert("RGB")
    boosted = ImageOps.autocontrast(rgb.convert("L")).convert("RGB")
    chunks = [ocr_image_text(rgb), ocr_image_text(boosted)]
    return "\n".join(chunk for chunk in chunks if chunk.strip())


def tesseract_available() -> bool:
    return shutil.which("tesseract") is not None


def lookup_box_label(image: Image.Image, catalog_models: Iterable[str]) -> dict[str, object]:
    if not tesseract_available():
        return {
            "tokens": [],
            "mapped": {},
            "status": "abstain_no_ocr",
            "sku": None,
            "text": "",
            "confirmed_tokens": [],
            "tesseract": False,
        }
    text = ocr_box_image(image)
    tokens = extract_sku_tokens(text)
    resolved = resolve_catalog_sku(tokens, catalog_models)
    resolved["text"] = text
    resolved["confirmed_tokens"] = [token for token in tokens if is_confirmed_sku(token)]
    resolved["tesseract"] = True
    return resolved
