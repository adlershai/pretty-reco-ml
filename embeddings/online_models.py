"""Currently online website models from the Google Merchant feed."""

from __future__ import annotations

import csv
import io
import logging
import os
import time
import urllib.request
from typing import Iterable

logger = logging.getLogger("embeddings.online_models")

DEFAULT_ONLINE_URL = "https://step-ans.adler.co.il/data/google_merchant.csv"
CACHE_TTL_SEC = 900
FETCH_TIMEOUT_SEC = 30

_CACHE: dict[str, object] = {"at": 0.0, "models": None, "url": ""}


def online_url() -> str:
    return os.environ.get("WATERMARK_ONLINE_URL", DEFAULT_ONLINE_URL).strip() or DEFAULT_ONLINE_URL


def parse_online_models(csv_text: str) -> set[str]:
    reader = csv.DictReader(io.StringIO(csv_text))
    models: set[str] = set()
    for row in reader:
        availability = str(row.get("availability") or "").strip().lower()
        if availability and availability != "in stock":
            continue
        code = str(row.get("mpn") or row.get("id") or "").strip()
        if code:
            models.add(code)
    return models


def fetch_online_models(url: str | None = None) -> set[str]:
    target = url or online_url()
    request = urllib.request.Request(target, headers={"User-Agent": "pretty-reco-ml/watermark"})
    with urllib.request.urlopen(request, timeout=FETCH_TIMEOUT_SEC) as response:
        raw = response.read().decode("utf-8-sig")
    models = parse_online_models(raw)
    if not models:
        raise RuntimeError("online model list is empty")
    return models


def load_online_models(*, refresh: bool = False) -> set[str] | None:
    """Return the current online set, or None when the feed cannot be read."""
    now = time.time()
    url = online_url()
    cached = _CACHE.get("models")
    cached_at = float(_CACHE.get("at") or 0.0)
    cached_url = str(_CACHE.get("url") or "")
    if (
        not refresh
        and isinstance(cached, set)
        and cached_url == url
        and now - cached_at < CACHE_TTL_SEC
    ):
        return set(cached)
    try:
        models = fetch_online_models(url)
    except Exception:
        logger.exception("online model list unavailable")
        return None
    _CACHE["at"] = now
    _CACHE["models"] = set(models)
    _CACHE["url"] = url
    logger.info("online models loaded: %s", len(models))
    return set(models)


def filter_online(codes: Iterable[str], online: set[str]) -> list[str]:
    kept: list[str] = []
    seen: set[str] = set()
    for code in codes:
        model = str(code).strip()
        if not model or model in seen or model not in online:
            continue
        seen.add(model)
        kept.append(model)
    return kept
