"""Порог-развёртка по внешнему детектору (Glowlytics acne_detector) на парах пользователя.

Метки считаются один раз, boxes сохраняются — дальше пороги перебираются
без повторного запуска модели.

Запуск:
    python3 tools/sweep_glowlytics.py PAIRS WORK ONNX [--frames 39]
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from calibrate_pairs04 import labels, read_rgb
from eval_glowlytics import detect

THRESHOLDS = (0.05, 0.15, 0.25, 0.40, 0.60, 0.80)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('pairs', type=Path)
    ap.add_argument('work', type=Path)
    ap.add_argument('onnx', type=Path)
    ap.add_argument('--frames', type=int, default=39)
    a = ap.parse_args()
    cv2.setNumThreads(2)
    sess = ort.InferenceSession(str(a.onnx), providers=['CPUExecutionProvider'])
    out = {}
    for path in sorted(a.pairs.glob('before (*.jpg'), key=lambda p: int(p.stem.split('(')[1][:-1])):
        i = int(path.stem.split('(')[1][:-1])
        if i > 44:
            continue
        f = a.work / f'{i}.f'
        skin_file = a.work / f'{i}.f.skin'
        orig = a.work / f'{i}_orig.png'
        if not (f.exists() and skin_file.exists() and orig.exists()):
            continue
        b = read_rgb(orig)
        aft = read_rgb(a.pairs / f'after ({i}).jpg')
        if aft.shape != b.shape:
            aft = cv2.resize(aft, (b.shape[1], b.shape[0]), interpolation=cv2.INTER_AREA)
        h, w = b.shape[:2]
        skin = np.fromfile(skin_file, np.uint8).reshape(h, w) > 175
        try:
            pos, neg = labels(b, aft, skin)
        except ValueError:
            continue
        boxes = detect(sess, cv2.cvtColor(b, cv2.COLOR_RGB2BGR), conf=0.0)
        rows = []
        for th in THRESHOLDS:
            sel = [x for x in boxes if x[4] >= th]
            hit = sum(1 for fx, fy, fw, fh, cf in sel
                      if pos[int(np.clip(fy*h, 0, h-1)), int(np.clip(fx*w, 0, w-1))])
            in_skin = sum(1 for fx, fy, fw, fh, cf in sel
                          if skin[int(np.clip(fy*h, 0, h-1)), int(np.clip(fx*w, 0, w-1))])
            covered = np.zeros((h, w), bool)
            for fx, fy, fw, fh, cf in sel:
                x0 = int(np.clip((fx-fw/2)*w, 0, w-1)); x1 = int(np.clip(np.ceil((fx+fw/2)*w), 0, w))
                y0 = int(np.clip((fy-fh/2)*h, 0, h-1)); y1 = int(np.clip(np.ceil((fy+fh/2)*h), 0, h))
                if x1 > x0 and y1 > y0:
                    covered[y0:y1, x0:x1] = True
            n, lab = cv2.connectedComponents(pos.astype(np.uint8), connectivity=8)
            comps = [k for k in range(1, n) if int((lab == k).sum()) >= 8]
            hitc = sum(1 for k in comps if covered[lab == k].any())
            rows.append(dict(th=th, n=len(sel), prec=hit/max(len(sel), 1),
                             in_skin=in_skin/max(len(sel), 1),
                             cover=hitc/max(len(comps), 1)))
        out[i] = rows
        print(i, ' '.join(f'{r["th"]:.2f}:n={r["n"]},p={r["prec"]:.2f},c={r["cover"]:.2f}' for r in rows), flush=True)
    (a.work/'glow_sweep.json').write_text(json.dumps(out, indent=1))
    print('\nСРЕДНЕЕ по кадрам:')
    for k, th in enumerate(THRESHOLDS):
        sel = [v[k] for v in out.values()]
        print(f'  порог {th:.2f}: boxes={np.mean([s["n"] for s in sel]):6.1f} '
              f'точность={np.mean([s["prec"] for s in sel]):.3f} '
              f'на коже={np.mean([s["in_skin"] for s in sel]):.3f} '
              f'покрытие правок={np.mean([s["cover"] for s in sel]):.3f}')


if __name__ == '__main__':
    main()
