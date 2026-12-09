"""Подготовка обучающей выборки из пар «до/после» пользователя.

Структура повторяет прежнюю (/tmp/pd2), но живёт в workspace:
  {i}_b.png     — «до» (без потерь)
  {i}_a.png     — «после» (ретушь пользователя)
  {i}_d.npy     — карта разницы (макс по каналам, 0..255)
  {i}_skin.npy  — маска кожи (как в движке: YCbCr + majority-фильтр)
  scales.txt    — масштаб кадра (sqrt площади кожи) для каждого снимка
"""
import os
from pathlib import Path

import cv2
import numpy as np

PAIRS = Path("/workspace/work/pairs")
OUT = Path("/workspace/work/pd2")


def skin_mask(bgr):
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb = 128.0 - 0.168736 * r - 0.331264 * g + 0.5 * b
    cr = 128.0 + 0.5 * r - 0.418688 * g - 0.081312 * b
    ok = (y > 30) & (cb >= 77) & (cb <= 127) & (cr >= 133) & (cr <= 175) & (r > g) & (r > b)
    m = ok.astype(np.float32)
    dim = max(bgr.shape[:2])
    b1 = (cv2.GaussianBlur(m, (0, 0), 0.003 * dim) > 0.5).astype(np.float32)
    b2 = (cv2.GaussianBlur(b1, (0, 0), 0.006 * dim) > 0.5).astype(np.float32)
    soft = cv2.GaussianBlur(b2, (0, 0), 0.0015 * dim)
    area = float(b2.sum())
    scale = np.sqrt(area) if area >= 0.01 * m.size else np.sqrt(0.1 * m.size)
    return soft > 0.5, float(scale)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    scales = {}
    for i in range(1, 38):
        bp = PAIRS / ("before (%d).jpg" % i)
        ap = PAIRS / ("after (%d).jpg" % i)
        if not bp.exists() or not ap.exists():
            continue
        b = cv2.imread(str(bp))
        a = cv2.imread(str(ap))
        if b is None or a is None or b.shape != a.shape:
            print(i, "пропущен: не совпадают")
            continue
        cv2.imwrite(str(OUT / ("%d_b.png" % i)), b)
        cv2.imwrite(str(OUT / ("%d_a.png" % i)), a)
        d = np.abs(a.astype(np.int16) - b.astype(np.int16)).max(axis=2).astype(np.float32)
        np.save(OUT / ("%d_d.npy" % i), d)
        skin, sc = skin_mask(b)
        np.save(OUT / ("%d_skin.npy" % i), skin)
        scales[i] = sc
        print("%2d %4dx%-4d changed %7d  scale %6.0f" % (i, b.shape[1], b.shape[0], int((d > 14).sum()), sc), flush=True)
    with open(OUT / "scales.txt", "w") as f:
        for i, sc in scales.items():
            f.write("%d %f\n" % (i, sc))
    print("готово:", len(scales), "пар")


if __name__ == "__main__":
    main()
