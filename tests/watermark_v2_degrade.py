"""Screenshot and crop helpers for V2 watermark tests."""

from __future__ import annotations

from io import BytesIO

from PIL import Image


def _codec(image: Image.Image, fmt: str, **kw) -> Image.Image:
    buf = BytesIO()
    image.save(buf, format=fmt, **kw)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def jpeg(image, quality, subsampling=2):
    return _codec(image, "JPEG", quality=quality, subsampling=subsampling)


def publish(image: Image.Image) -> Image.Image:
    """Same chain as production stamping: JPEG 95, then WebP 80."""
    return _codec(jpeg(image, 95, 0), "WEBP", quality=80)


def _resize(image, side):
    return image.resize((side, side), Image.Resampling.LANCZOS)


def shot(image):
    return jpeg(_resize(image, 795), 75)


def offset(image):
    """Crop that is 24 px off vertically and 12 px horizontally."""
    im = shot(image)
    canvas = Image.new("RGB", im.size, (255, 255, 255))
    canvas.paste(im, (12, 24))
    return canvas


def partial_top(image):
    """Bottom 30% of the canvas cut off."""
    return shot(image).crop((0, 0, 795, 556))
