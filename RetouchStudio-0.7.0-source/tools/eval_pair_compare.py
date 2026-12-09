"""Покадровое сравнение «старая» vs «новая» ретушь на парах пользователя.

Запуск: python3 tools/eval_pair_compare.py <бинарник> <json-выход> [id,id,...]
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage as ndi

DATA = Path("/workspace/work/pd2")


def psnr(a, b):
    return 10 * np.log10(255 ** 2 / max(((a.astype(float) - b.astype(float)) ** 2).mean(), 1e-9))


def gt(i):
    d = np.load(DATA / ("%d_d.npy" % i)).astype(np.float32)
    m = ndi.binary_closing(d > 14, iterations=2)
    lab, n = ndi.label(m)
    sizes = ndi.sum(m, lab, range(1, n + 1))
    keep = [k + 1 for k, s in enumerate(sizes) if 6 <= s <= 3000]
    return lab, keep, m


def run_one(bin_path, i, strength=0.45):
    env = dict(os.environ, HEAL_DUMP=str(DATA / ("cmp_%d.txt" % i)))
    dp = Path(env["HEAL_DUMP"])
    if dp.exists():
        dp.unlink()
    out = DATA / ("cmp_%d" % i)
    subprocess.run([bin_path, str(DATA / ("%d_b.png" % i)), str(out), str(strength), "0", "0"], env=env, capture_output=True)
    lab, keep, m = gt(i)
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
    o = cv2.imread(str(DATA / ("cmp_%d_out.png" % i)))
    if o is None:
        return None
    return dict(id=i, recall=rec, precision=prec, dets=len(det),
                psnr_before=float(psnr(b, a)), psnr_ours=float(psnr(o, a)),
                psnr_orig=float(psnr(o, b)))


if __name__ == "__main__":
    bin_path = sys.argv[1]
    out_json = sys.argv[2]
    ids = [int(x) for x in sys.argv[3].split(",")] if len(sys.argv) > 3 else list(range(1, 38))
    res = []
    for i in ids:
        r = run_one(bin_path, i)
        if r:
            res.append(r)
            print(i, "recall %.2f precision %.2f psnr %.2f -> %.2f" % (r["recall"], r["precision"], r["psnr_before"], r["psnr_ours"]), flush=True)
    Path(out_json).write_text(json.dumps(res, indent=1))
    if res:
        print("ИТОГО recall %.3f precision %.3f | PSNR к ретуши пользователя: фото %.2f -> наша %.2f (%+.2f дБ)" % (
            np.mean([r["recall"] for r in res]), np.mean([r["precision"] for r in res]),
            np.mean([r["psnr_before"] for r in res]), np.mean([r["psnr_ours"] for r in res]),
            np.mean([r["psnr_ours"] for r in res]) - np.mean([r["psnr_before"] for r in res])))
