"""Overlay detection points on the source image and build before/after full views."""
import sys
from pathlib import Path
import cv2
import numpy as np

def dets_of(p):
    out = []
    p = Path(p)
    if p.exists():
        for line in p.read_text().splitlines():
            x, y, a = line.split()
            out.append((float(x), float(y), int(a)))
    return out

def main(src, out_png, tag):
    b = cv2.imread(str(src))
    a = cv2.imread(str(out_png))
    ds = dets_of(str(tag) + ".dets")
    h, w = b.shape[:2]
    ov = b.copy()
    for (x, y, ar) in ds:
        cv2.circle(ov, (int(x), int(y)), max(4, int(ar ** 0.5) + 4), (0, 255, 255), 2)
    side = np.hstack([b, np.full((h, 8, 3), 255, np.uint8), a])
    cv2.imwrite(str(tag) + ".full.png", side)
    small = cv2.resize(ov, (900, int(900 * h / w)))
    cv2.imwrite(str(tag) + ".overlay.png", small)
    print("dets", len(ds), "->", str(tag) + ".full.png", str(tag) + ".overlay.png")

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3])
