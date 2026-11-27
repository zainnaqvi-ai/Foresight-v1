"""Originals are read-only. Use displayed pixels after HEIF container or EXIF rotation."""

from contextlib import contextmanager
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from PIL import Image, ImageOps

FORMATS = {".jpg": "JPEG", ".jpeg": "JPEG", ".png": "PNG", ".webp": "WEBP",
           ".heic": "HEIF", ".heif": "HEIF"}


def read_photo(path):
    expected = FORMATS.get(path.suffix.lower())
    if expected is None:
        raise ValueError("Use an original JPEG, PNG, WebP, HEIC or HEIF still photograph.")
    if expected == "HEIF":
        try:
            from pillow_heif import register_heif_opener
        except ImportError as exc:
            raise ValueError("HEIC/HEIF needs pillow-heif in the project environment.") from exc
        register_heif_opener()
    with Image.open(path) as image:
        if image.format != expected:
            raise ValueError(f"The file contains {image.format} but its extension indicates {expected}.")
        if getattr(image, "n_frames", 1) != 1:
            raise ValueError("Choose a single still photograph from your camera.")
        displayed = ImageOps.exif_transpose(image)
        if "A" in displayed.getbands() or "transparency" in displayed.info:
            background = Image.new("RGBA", displayed.size, "white")
            background.alpha_composite(displayed.convert("RGBA"))
            return background.convert("RGB")
        return displayed.convert("RGB")


def file_hash(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def pixel_hash(image):
    digest = sha256(str(image.size).encode("ascii"))
    for y in range(0, image.height, 256):
        digest.update(image.crop((0, y, image.width, min(y + 256, image.height))).tobytes())
    return digest.hexdigest()


@contextmanager
def atomic_output(path):
    path = Path(path)
    with NamedTemporaryFile(dir=path.parent, prefix="." + path.name + ".", delete=False) as temp:
        pending = Path(temp.name)
    try:
        yield pending
        os.replace(pending, path)
    finally:
        pending.unlink(missing_ok=True)


def write_json(path, values):
    path.parent.mkdir(parents=True, exist_ok=True)
    with atomic_output(path) as pending:
        pending.write_text(json.dumps(values, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
