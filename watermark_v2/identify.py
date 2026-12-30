"""V2-first identification. Any V2 failure goes straight to recognition fallback, never to V1."""

from __future__ import annotations

from typing import Any, Callable

from PIL import Image

from watermark_v2.coding import Codebook
from watermark_v2.config import CYCLE1, V2Config
from watermark_v2.detect import decode, make_codebook


class V2Identifier:
    def __init__(self, catalog: dict[str, int], cfg: V2Config = CYCLE1):
        """catalog maps model code to model_id for the full catalog."""
        self.cfg = cfg
        self.codes: dict[int, list[str]] = {}
        for code, model_id in catalog.items():
            self.codes.setdefault(int(model_id), []).append(code)
        self.book: Codebook = make_codebook(self.codes, cfg)

    def identify(
        self,
        image: Image.Image,
        online: set[str] | None,
        fallback: Callable[[Image.Image], list[dict[str, Any]]],
    ) -> dict[str, Any]:
        read = decode(image, self.book, self.cfg)
        info = {"model_id": read.model_id, "score": round(read.score, 4), "margin": round(read.margin, 4),
                "accepted": False, "reason": read.reason, "version": "v2"}
        if online is None:
            info["reason"] = "online_list_unavailable"
            return {"status": "uncertain", "match": None, "candidates": [], "watermark": info}
        if read.accepted:
            live = [code for code in self.codes.get(read.model_id, []) if code in online]
            if live:
                match = {"model": live[0], "model_id": read.model_id, "score": read.score, "best_image_type": "watermark_v2"}
                info["accepted"] = True
                return {"status": "match", "match": match, "candidates": [match], "watermark": info}
            info["reason"] = "model_offline"
        kept = [hit for hit in fallback(image)[:10] if hit.get("model") in online]
        return {"status": "needs_verification" if kept else "uncertain", "match": None, "candidates": kept, "watermark": info}
