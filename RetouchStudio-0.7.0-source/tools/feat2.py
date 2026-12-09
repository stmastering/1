"""Признаки для детектора дефектов (те же, что считает движок: 9 DoG + 2 контекста).

Положительные примеры — пиксели, которые пользователь изменил при ретуши;
отрицательные — кожа в стороне от любых правок.
"""
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage as ndi
from scipy.ndimage import gaussian_filter as G

DATA = Path("/workspace/work/pd2")
SIG = [1.2, 2.5, 5.0]


def feats(img, k):
    r, g, b = img[..., 0], img[..., 1], img[..., 2]
    F = []
    for s0 in SIG:
        sa = max(s0 * k, 0.8)
        sb = max(3 * s0 * k, 2.4)
        for c in (r, g, b):
            F.append(G(c, sa) - G(c, sb))
    y = 0.299 * r + 0.587 * g + 0.114 * b
    sc = max(15 * k, 4.0)
    F.append(G(y, sc))
    F.append(G(r - g, sc))
    return np.stack(F, -1).astype(np.float32)


def labels(i):
    d = np.load(DATA / ("%d_d.npy" % i)).astype(np.float32)
    m = ndi.binary_closing(d > 14, iterations=2)
    lab, n = ndi.label(m)
    sizes = ndi.sum(m, lab, range(1, n + 1))
    keep = np.isin(lab, [k + 1 for k, s in enumerate(sizes) if 6 <= s <= 3000])
    near = ndi.binary_dilation(m, iterations=8)
    return keep, near


def main(ids):
    sc = dict(l.split() for l in open(DATA / "scales.txt"))
    rng = np.random.default_rng(0)
    for i in ids:
        b = cv2.imread(str(DATA / ("%d_b.png" % i)))[..., ::-1].astype(np.float32) / 255
        h, w = b.shape[:2]
        k = float(sc[str(i)]) / 1713
        skin = np.load(DATA / ("%d_skin.npy" % i))
        keep, near = labels(i)
        F = feats(b, k)
        pi = np.argwhere(keep & skin)
        ni = np.argwhere(skin & ~near)
        ni = ni[rng.choice(len(ni), min(25000, len(ni)), replace=False)]
        if len(pi) > 25000:
            pi = pi[rng.choice(len(pi), 25000, replace=False)]
        if len(pi) == 0:
            print(i, "нет положительных примеров, пропуск", flush=True)
            continue
        np.savez(DATA / ("F%d.npz" % i), P=F[pi[:, 0], pi[:, 1]], N=F[ni[:, 0], ni[:, 1]])
        print(i, len(pi), len(ni), flush=True)


if __name__ == "__main__":
    ids = [int(x) for x in sys.argv[1:]] if len(sys.argv) > 1 else list(range(1, 38))
    main(ids)
