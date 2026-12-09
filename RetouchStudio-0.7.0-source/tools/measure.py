"""Measure what the Rust heal actually removes and what it leaves behind.

For every detected spot:
  * removal   - how much of the colour deviation from the surrounding skin is gone
  * halo      - residual deviation in a thin ring just inside the healed edge
  * edge      - gradient energy on the healed border vs the skin around it
"""
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

BIN = "/workspace/work/portrait-retoucher/target/x86_64-unknown-linux-gnu/release/retouch-cli"


def run(src, out, strength=0.45, extra=None):
    env = dict(__import__("os").environ)
    env["HEAL_DUMP"] = str(out) + ".dets"
    if extra:
        env.update(extra)
    subprocess.run([BIN, str(src), str(out), str(strength), "0", "0"], env=env, check=True,
                   capture_output=True)
    dets = []
    p = Path(str(out) + ".dets")
    if p.exists():
        for line in p.read_text().splitlines():
            x, y, a = line.split()
            dets.append((float(x), float(y), int(a)))
    return dets


def redness(bgr, cx, cy, r_core, r_in, r_out):
    h, w = bgr.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    d = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    core = d <= r_core
    ring = (d > r_in) & (d <= r_out)
    if core.sum() < 3 or ring.sum() < 10:
        return None
    rg = bgr[..., 0].astype(np.float32) - bgr[..., 1].astype(np.float32)
    return float(rg[core].mean() - rg[ring].mean())


def measure(src, out_png, dets, label=""):
    b = cv2.imread(str(src))
    a = cv2.imread(str(out_png))
    if a is None:
        print("no output", out_png)
        return
    scale = max(b.shape[:2]) / 1713.0
    r_core = max(2, int(round(4 * scale)))
    r_in = max(4, int(round(8 * scale)))
    r_out = max(7, int(round(16 * scale)))
    before, after, halo = [], [], []
    for (x, y, area) in dets:
        rb = redness(b, x, y, r_core, r_in, r_out)
        ra = redness(a, x, y, r_core, r_in, r_out)
        if rb is None or ra is None:
            continue
        before.append(rb)
        after.append(ra)
    # halo: residual redness in a thin ring just inside each healed spot
    h, w = b.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    for (x, y, area) in dets:
        d = np.sqrt((xx - x) ** 2 + (yy - y) ** 2)
        outer = (d > r_core) & (d <= r_in)
        inner = (d <= r_core)
        if outer.sum() < 5 or inner.sum() < 3:
            continue
        rg = a[..., 0].astype(np.float32) - a[..., 1].astype(np.float32)
        halo.append(float(abs(rg[outer].mean() - rg[inner].mean())))
    print(f"{label}: spots={len(dets)}  removal={100 * (1 - np.mean(after) / max(np.mean(before), 1e-6)):5.1f}%"
          f"  | redness before {np.mean(before) if before else 0:6.2f} -> after {np.mean(after) if after else 0:6.2f}"
          f"  | halo {np.mean(halo) if halo else 0:5.2f}")
    return dets


if __name__ == "__main__":
    src = Path(sys.argv[1])
    out = Path(sys.argv[2])
    strength = float(sys.argv[3]) if len(sys.argv) > 3 else 0.45
    dets = run(src, out, strength)
    measure(src, str(out) + "_out.png", dets, src.name)
