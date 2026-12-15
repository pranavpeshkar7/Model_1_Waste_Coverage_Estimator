"""
resize_images.py - shrink photos to max 1600 px on the long side, so the zip is small
and the upload to Colab is fast. Also fixes phone rotation.

Usage (VS Code terminal, venv active):
  python resize_images.py "C:\\path\\to\\original_photos" "C:\\path\\to\\resized" 200

The 3rd argument (optional) = how many images to take. Output files are numbered
(0000_name.jpg, 0001_name.jpg, ...) so names never clash.
"""
import sys
from pathlib import Path

from PIL import Image, ImageOps

if len(sys.argv) < 3:
    sys.exit('Usage: python resize_images.py "<source folder>" "<output folder>" [max_images]')

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
limit = int(sys.argv[3]) if len(sys.argv) > 3 else None
MAX_SIDE = 1600

dst.mkdir(parents=True, exist_ok=True)
files = [f for f in sorted(src.rglob("*")) if f.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp")]
if limit:
    files = files[:limit]

for n, f in enumerate(files):
    im = ImageOps.exif_transpose(Image.open(f)).convert("RGB")   # apply phone rotation
    im.thumbnail((MAX_SIDE, MAX_SIDE))
    im.save(dst / f"{n:04d}_{f.stem}.jpg", quality=90)
print(f"Done: {len(files)} images -> {dst}")
