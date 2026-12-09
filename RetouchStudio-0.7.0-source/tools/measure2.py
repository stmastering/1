"""Глобальная оценка ретуши (не зависит от того, что нашёл детектор).

  spots   - число заметных пятен (красных и тёмных) в области кожи;
  peak    - 99.5-й перцентиль избытка покраснения над местным уровнем кожи;
  dark    - то же для тёмных пятен;
  texture - сохранена ли микротекстура кожи;
  changed - доля изменённых пикселей, maxdiff - максимальное изменение.
"""
import sys
from pathlib import Path
import cv2
import numpy as np


def skin_mask(bgr):
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb = 128 - 0.168736 * r - 0.331264 * g + 0.5 * b
    cr = 128 + 0.5 * r - 0.418688 * g - 0.081312 * b
    ok = (y > 30) & (cb >= 77) & (cb <= 127) & (cr >= 133) & (cr <= 175) & (r > g) & (r > b)
    m = ok.astype(np.uint8) * 255
    k = max(3, int(max(bgr.shape[:2]) * 0.01))
    kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, kern)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, kern)
    return m


def background(plane, k):
    kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    out = cv2.morphologyEx(plane, cv2.MORPH_CLOSE, kern)
    return cv2.morphologyEx(out, cv2.MORPH_OPEN, kern)


def count_blobs(mask):
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    return sum(1 for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= 4)


def analyse(bgr, mask):
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
    rg = rgb[..., 0] - rgb[..., 1]
    lum = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    k = max(7, int(max(bgr.shape[:2]) * 0.012) | 1)
    brg = background(rg, k)
    blum = background(lum, k)
    red_ex = rg - brg
    dark_ex = blum - lum
    sel = mask > 0
    red_blobs = count_blobs(sel & (red_ex > 3.0))
    dark_blobs = count_blobs(sel & (dark_ex > 6.0))
    peak = float(np.percentile(red_ex[sel], 99.5)) if sel.any() else 0.0
    hp = lum - cv2.blur(lum, (5, 5))
    tex = float(hp[sel].std()) if sel.any() else 0.0
    return dict(spots=red_blobs + dark_blobs, red=red_blobs, dark=dark_blobs, peak=peak, tex=tex)


def report(src, out, tag):
    b = cv2.imread(str(src))
    a = cv2.imread(str(out))
    if a is None or b is None:
        print(tag, "нет файла")
        return
    mask = skin_mask(b)
    ab = analyse(b, mask)
    aa = analyse(a, mask)
    d = np.abs(a.astype(np.float32) - b.astype(np.float32)).max(axis=2)
    changed = float((d > 1.5).mean() * 100)
    print("%-24s spots %4d -> %4d (кр %3d->%3d, тм %3d->%3d) | peak %5.2f -> %5.2f | текстур %5.2f -> %5.2f | изменено %5.2f%%" % (
          tag, ab["spots"], aa["spots"], ab["red"], aa["red"], ab["dark"], aa["dark"],
          ab["peak"], aa["peak"], ab["tex"], aa["tex"], changed))


if __name__ == "__main__":
    src_dir, out_dir = sys.argv[1], sys.argv[2]
    for nm in sys.argv[3:]:
        report(Path(src_dir) / (nm + ".jpg"), Path(out_dir) / (nm + "_out.png"), nm)
