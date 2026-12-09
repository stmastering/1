"""Пересчёт метрик для «новой» версии по уже сохранённым результатам o_{i}_out.png."""
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage as ndi

DATA = Path("/workspace/work/pd2")


def psnr(a, b):
    return 10 * np.log10(255 ** 2 / max(((a.astype(float) - b.astype(float)) ** 2).mean(), 1e-9))


def metrics(i):
    d = np.load(DATA / ("%d_d.npy" % i)).astype(np.float32)
    m = ndi.binary_closing(d > 14, iterations=2)
    lab, n = ndi.label(m)
    sizes = ndi.sum(m, lab, range(1, n + 1))
    keep = [k + 1 for k, s in enumerate(sizes) if 6 <= s <= 3000]
    dp = DATA / ("det_%d.txt" % i)
    det = []
    if dp.exists():
        det = [tuple(map(float, l.split())) for l in dp.read_text().splitlines()]
    h, w = m.shape
    dm = ndi.binary_dilation(m, iterations=6)
    pts = [(int(round(y)), int(round(x))) for x, y, a in det if 0 <= int(round(y)) < h and 0 <= int(round(x)) < w]
    prec = float(np.mean([dm[y, x] for y, x in pts])) if pts else 0.0
    dl = np.zeros((h, w), bool)
    for y, x in pts:
        dl[y, x] = True
    dl = ndi.binary_dilation(dl, iterations=8)
    rec = float(np.mean([dl[lab == k].any() for k in keep])) if keep else 1.0
    b = cv2.imread(str(DATA / ("%d_b.png" % i)))
    a = cv2.imread(str(DATA / ("%d_a.png" % i)))
    o = cv2.imread(str(DATA / ("o_%d_out.png" % i)))
    if o is None:
        return None
    return dict(id=i, recall=rec, precision=prec, dets=len(det),
                psnr_before=float(psnr(b, a)), psnr_ours=float(psnr(o, a)),
                psnr_orig=float(psnr(o, b)))


if __name__ == "__main__":
    out_json = sys.argv[1] if len(sys.argv) > 1 else "/workspace/work/meas/new_subset.json"
    ids = [int(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else [1, 7, 16, 20, 33, 37]
    res = []
    for i in ids:
        r = metrics(i)
        if r:
            res.append(r)
            print(i, "recall %.2f precision %.2f psnr %.2f -> %.2f" % (r["recall"], r["precision"], r["psnr_before"], r["psnr_ours"]), flush=True)
    Path(out_json).write_text(json.dumps(res, indent=1))
    if res:
        print("ИТОГО recall %.3f precision %.3f | PSNR к ретуши пользователя: фото %.2f -> наша %.2f (%+.2f дБ)" % (
            np.mean([r["recall"] for r in res]), np.mean([r["precision"] for r in res]),
            np.mean([r["psnr_before"] for r in res]), np.mean([r["psnr_ours"] for r in res]),
            np.mean([r["psnr_ours"] for r in res]) - np.mean([r["psnr_before"] for r in res])))
