"""SPIKE: small copies of scans to look at when writing the `district` column of inputs/page_kinds.csv.
usage: thumbs.py OUT_DIR series/sheet [series/sheet ...]   (1,568 px on the long side, JPEG)"""
import sys
from pathlib import Path

from PIL import Image

Image.MAX_IMAGE_PIXELS = None
PIPE = Path(__file__).resolve().parents[3]
out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
for sid in sys.argv[2:]:
    im = Image.open(PIPE / "data" / "work" / sid / "page.png").convert("L")
    im.thumbnail((1568, 1568))
    p = out / (sid.replace("/", "__") + ".jpg")
    im.save(p, quality=80)
    print(p, im.size)
