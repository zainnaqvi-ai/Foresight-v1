"""Create the EXIF fixture for the production UI check, using the existing smoke pair."""
from pathlib import Path
from PIL import Image, ImageOps

root = Path(__file__).resolve().parents[2]
dest = root / "artifacts/production-preview"
dest.mkdir(parents=True, exist_ok=True)
with Image.open(root / "artifacts/smoke/query.png") as image:
    tags = Image.Exif()
    tags[274] = 6
    image.transpose(Image.Transpose.ROTATE_90).save(dest / "oriented.jpg", quality=96, subsampling=0, exif=tags)
with Image.open(dest / "oriented.jpg") as encoded:
    ImageOps.exif_transpose(encoded).save(dest / "oriented-reference.png")
