"""Сравнение: исходник — наша ретушь — ретушь пользователя (по парам из 1.rar)."""
import sys
from pathlib import Path

import cv2
import numpy as np

DATA = Path("/workspace/work/pd2")
OUT = Path("/workspace/work/output")


def panel(img, w, h, label):
    s = min(w / img.shape[1], h / img.shape[0])
    r = cv2.resize(img, (int(img.shape[1] * s), int(img.shape[0] * s)))
    canvas = np.zeros((h, w, 3), np.uint8)
    y0 = (h - r.shape[0]) // 2
    x0 = (w - r.shape[1]) // 2
    canvas[y0:y0 + r.shape[0], x0:x0 + r.shape[1]] = r
    cv2.putText(canvas, label, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    return canvas


def main(ids):
    OUT.mkdir(parents=True, exist_ok=True)
    for i in ids:
        b = cv2.imread(str(DATA / ("%d_b.png" % i)))
        a = cv2.imread(str(DATA / ("%d_a.png" % i)))
        o = cv2.imread(str(DATA / ("o_%d_out.png" % i)))
        if b is None or a is None or o is None:
            print(i, "нет файлов")
            continue
        h = 900
        w = int(b.shape[1] * h / b.shape[0])
        strip = np.hstack([panel(b, w, h, "before"), panel(o, w, h, "ours"), panel(a, w, h, "your retouch")])
        sep = np.full((h, 6, 3), 255, np.uint8)
        strip = np.hstack([strip[:, :w], sep, strip[:, w:2 * w], sep, strip[:, 2 * w:]])
        p = OUT / ("pair_%02d_compare.jpg" % i)
        cv2.imwrite(str(p), strip, [cv2.IMWRITE_JPEG_QUALITY, 92])
        print("записан", p)


if __name__ == "__main__":
    ids = [int(x) for x in sys.argv[1:]] if len(sys.argv) > 1 else [1, 7, 16, 20, 33]
    main(ids)
