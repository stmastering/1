"""Оценка ретуши на парах «до/после» пользователя.

  recall    — доля правок пользователя, которые наш детектор увидел,
  precision — доля наших находок, попавших в правки пользователя,
  PSNR      — насколько наш результат близок к ретуши пользователя.
"""
import os
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage as ndi

DATA = Path("/workspace/work/pd2")
BIN = os.environ.get("RETouch_BIN", "/workspace/work/portrait-retoucher/target/x86_64-unknown-linux-gnu/release/retouch-cli")


def psnr(a, b):
    return 10 * np.log10(255 ** 2 / max(((a.astype(float) - b.astype(float)) ** 2).mean(), 1e-9))


def gt_mask(i):
    d = np.load(DATA / ("%d_d.npy" % i)).astype(np.float32)
    m = ndi.binary_closing(d > 14, iterations=2)
    lab, n = ndi.label(m)
    sizes = ndi.sum(m, lab, range(1, n + 1))
    keep = [k + 1 for k, s in enumerate(sizes) if 6 <= s <= 3000]
    return lab, keep, m


def run(ids, tau=None, strength=0.45, extra=None, label=""):
    R, P, T, G0, G1 = [], [], [], [], []
    for i in ids:
        env = dict(os.environ, HEAL_DUMP=str(DATA / ("det_%d.txt" % i)))
        if tau is not None:
            env["HEAL_TAU_HI"] = str(tau)
        if extra:
            env.update(extra)
        dp = Path(env["HEAL_DUMP"])
        if dp.exists():
            dp.unlink()
        subprocess.run([BIN, str(DATA / ("%d_b.png" % i)), str(DATA / ("o_%d" % i)), str(strength), "0", "0"], env=env, capture_output=True)
        lab, keep, m = gt_mask(i)
        det = []
        if dp.exists():
            det = [tuple(map(float, l.split())) for l in dp.read_text().splitlines()]
        h, w = m.shape
        dm = ndi.binary_dilation(m, iterations=6)
        pts = [(int(round(y)), int(round(x))) for x, y, a in det if 0 <= int(round(y)) < h and 0 <= int(round(x)) < w]
        P.append(np.mean([dm[y, x] for y, x in pts]) if pts else 1.0)
        dl = np.zeros((h, w), bool)
        for y, x in pts:
            dl[y, x] = True
        dl = ndi.binary_dilation(dl, iterations=8)
        R.append(np.mean([dl[lab == k].any() for k in keep]) if keep else 1.0)
        T.append(len(det))
        b = cv2.imread(str(DATA / ("%d_b.png" % i)))
        a = cv2.imread(str(DATA / ("%d_a.png" % i)))
        o = cv2.imread(str(DATA / ("o_%d_out.png" % i)))
        if o is None:
            continue
        G0.append(psnr(b, a))
        G1.append(psnr(o, a))
    print("%s recall %.3f  precision %.3f  находок/кадр %5.1f | PSNR к ретуши пользователя: до %.2f -> наша %.2f (%+.2f дБ)" % (
          label, np.mean(R), np.mean(P), np.mean(T), np.mean(G0), np.mean(G1), np.mean(G1) - np.mean(G0)))
    return dict(recall=float(np.mean(R)), precision=float(np.mean(P)), dets=float(np.mean(T)), psnr_before=float(np.mean(G0)), psnr_ours=float(np.mean(G1)))


if __name__ == "__main__":
    ids = [int(x) for x in sys.argv[1].split(",")] if len(sys.argv) > 1 else list(range(1, 38))
    taus = [float(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else [3.0]
    strength = float(sys.argv[3]) if len(sys.argv) > 3 else 0.45
    for tau in taus:
        run(ids, tau=tau, strength=strength, label="tau %4.1f" % tau)
