"""Simulated degradations for the issue 37 comparison."""

from __future__ import annotations

from io import BytesIO

from PIL import Image, ImageDraw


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


def shift(image):
    im = shot(image)
    canvas = Image.new("RGB", im.size, (255, 255, 255))
    canvas.paste(im, (0, -3))
    return canvas


def whatsapp(image):
    """Screenshot, then a second resize and recompression."""
    return jpeg(_resize(shot(image), 720), 70)


def offset(image):
    """Crop that is 24 px off vertically and 12 px horizontally."""
    im = shot(image)
    canvas = Image.new("RGB", im.size, (255, 255, 255))
    canvas.paste(im, (12, 24))
    return canvas


def rescale(image):
    """Crop about 3% too loose around the canvas."""
    im = shot(image)
    canvas = Image.new("RGB", im.size, (255, 255, 255))
    canvas.paste(_resize(im, 771), (9, 15))
    return canvas


def partial_top(image):
    """Bottom 30% of the canvas cut off."""
    return shot(image).crop((0, 0, 795, 556))


def partial_bottom(image):
    """Top 30% of the canvas cut off."""
    return shot(image).crop((0, 239, 795, 795))


def page(image):
    """Full phone screenshot with no crop at all."""
    canvas = Image.new("RGB", (945, 2048), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle((0, 0, 944, 400), fill=(30, 30, 32))
    canvas.paste(_resize(image, 795), (75, 505))
    draw.rectangle((95, 1340, 455, 1700), fill=(233, 224, 225))
    draw.rectangle((490, 1340, 850, 1700), fill=(233, 224, 225))
    return jpeg(canvas, 80)


DEGRADATIONS = {
    "webp": lambda im: im,
    "shot": shot,
    "shift": shift,
    "whatsapp": whatsapp,
    "offset": offset,
    "rescale": rescale,
    "partial_top": partial_top,
    "partial_bottom": partial_bottom,
    "page": page,
}
