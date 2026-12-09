"""Build side-by-side before/after crops around detected spots."""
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

def main(src, out_png, tag, n=6, half=42):
    b = cv2.imread(str(src))
    a = cv2.imread(str(out_png))
    if a is None:
        print("missing", out_png); return
    ds = dets_of(str(tag) + ".dets")
    ds.sort(key=lambda t: -t[2])
    ds = ds[:n]
    h, w = b.shape[:2]
    sc = max(h, w) / 1713.0
    half = max(12, int(half * sc))
    tiles = []
    for (x, y, ar) in ds:
        x, y = int(x), int(y)
        x0, y0 = max(0, x - half), max(0, y - half)
        x1, y1 = min(w, x + half), min(h, y + half)
        cb = b[y0:y1, x0:x1]
        ca = a[y0:y1, x0:x1]
        z = 4
        cb = cv2.resize(cb, None, fx=z, fy=z, interpolation=cv2.INTER_NEAREST)
        ca = cv2.resize(ca, None, fx=z, fy=z, interpolation=cv2.INTER_NEAREST)
        sep = np.full((cb.shape[0], 4, 3), 255, np.uint8)
        tiles.append(np.hstack([cb, sep, ca]))
    if not tiles:
        print("no dets"); return
    mh = min(t.shape[0] for t in tiles)
    tiles = [t[:mh] for t in tiles]
    cols = 3
    rows = []
    for i in range(0, len(tiles), cols):
        row = tiles[i:i + cols]
        while len(row) < cols:
            row.append(np.zeros_like(row[0]))
        rows.append(np.hstack(row))
    dst = str(tag) + ".crops.png"
    cv2.imwrite(dst, np.vstack(rows))
    print("wrote", dst, "tiles", len(tiles))

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3])
