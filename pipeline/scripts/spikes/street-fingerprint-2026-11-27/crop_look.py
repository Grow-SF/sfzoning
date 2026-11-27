"""SPIKE: full-size crops of a placement's warped scan and of the same area with the detected street, side by side.
usage: crop_look.py SERIES SHEET NAME X0 Y0 X1 Y1   (the box in points_streets.jpg's own px)"""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import sheetdata  # noqa: E402

series, sheet, name = sys.argv[1:4]
x0, y0, x1, y1 = map(float, sys.argv[4:8])
folder = sheetdata.OUT / "placed" / series / sheet
full = cv2.imread(str(folder / "warped.png"))
tint = cv2.imread(str(folder / "points_streets.jpg"))
f = full.shape[1] / tint.shape[1]
a = full[int(y0 * f):int(y1 * f), int(x0 * f):int(x1 * f)]
b = cv2.resize(tint[int(y0):int(y1), int(x0):int(x1)], (a.shape[1], a.shape[0]), interpolation=cv2.INTER_CUBIC)
out = folder / f"crop_{name}.jpg"
cv2.imwrite(str(out), np.hstack([a, np.full((a.shape[0], 12, 3), 255, np.uint8), b]), [cv2.IMWRITE_JPEG_QUALITY, 90])
print(out, a.shape)
