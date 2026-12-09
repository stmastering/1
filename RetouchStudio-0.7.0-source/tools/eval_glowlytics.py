"""Оценка внешнего детектора (Glowlytics acne_detector, YOLOv8s) на парах пользователя.

Сравнивается с основным детектором RetouchStudio на одних и тех же метках:
  * AUC/AP — качество ранжирования пикселей (как в calibrate_pairs04/062);
  * precision/recall по boxes — доля ложных срабатываний и покрытие правок.

Запуск:
    python3 tools/eval_glowlytics.py PAIRS WORK ONNX [--pairs 1,2,3]
"""
import argparse
import json
import re
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from sklearn.metrics import average_precision_score, roc_auc_score

from calibrate_pairs04 import labels, read_rgb

SIDE = 640


def letterbox(bgr):
    h, w = bgr.shape[:2]
    k = SIDE / max(w, h)
    nw, nh = round(w * k), round(h * k)
    x, y = (SIDE - nw) // 2, (SIDE - nh) // 2
    pad = np.full((SIDE, SIDE, 3), 114, np.uint8)
    pad[y:y + nh, x:x + nw] = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_AREA)
    return pad, (x, y, nw, nh)


def detect(sess, bgr, conf=0.05):
    pad, (x, y, nw, nh) = letterbox(bgr)
    blob = np.ascontiguousarray(pad.transpose(2, 0, 1)[None], dtype=np.float32) / 255.0
    out = sess.run(None, {sess.get_inputs()[0].name: blob})[0]
    assert out.shape == (1, 5, 8400), out.shape
    boxes = []
    for cx, cy, bw, bh, cf in out[0].T:
        if cf < conf:
            continue
        # координаты модели -> координаты кадра
        fx = (float(cx) - x) / nw
        fy = (float(cy) - y) / nh
        fw = float(bw) / nw
        fh = float(bh) / nh
        boxes.append((fx, fy, fw, fh, float(cf)))
    return boxes


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('pairs', type=Path)
    ap.add_argument('work', type=Path)
    ap.add_argument('onnx', type=Path)
    ap.add_argument('--pairs-filter', default='')
    a = ap.parse_args()
    cv2.setNumThreads(2)
    sess = ort.InferenceSession(str(a.onnx), providers=['CPUExecutionProvider'])
    ids = [int(v) for v in a.pairs_filter.split(',') if v.strip()] or \
          sorted(int(p.stem.split('(')[1][:-1]) for p in a.pairs.glob('before (*.jpg'))
    rows = []
    for i in ids:
        f = a.work / f'{i}.f'
        skin_file = a.work / f'{i}.f.skin'
        orig = a.work / f'{i}_orig.png'
        if not (f.exists() and skin_file.exists() and orig.exists()):
            print(f'{i}: нет данных, пропуск'); continue
        b = read_rgb(orig)
        aft = read_rgb(a.pairs / f'after ({i}).jpg')
        if aft.shape != b.shape:
            aft = cv2.resize(aft, (b.shape[1], b.shape[0]), interpolation=cv2.INTER_AREA)
        h, w = b.shape[:2]
        skin = np.fromfile(skin_file, np.uint8).reshape(h, w) > 175
        try:
            pos, neg = labels(b, aft, skin)
        except ValueError as e:
            print(f'{i}: {e}'); continue
        masks = [np.flatnonzero(z) for z in (pos, neg)]
        npos, nneg = map(len, masks)
        if min(npos, nneg) < 20:
            print(f'{i}: мало меток'); continue
        rng = np.random.default_rng(4200 + i)
        inds = np.r_[*[rng.choice(z, min(n, m), replace=False)
                       for z, n, m in zip(masks, (npos, nneg), (6000, 28000))]]
        y = np.arange(len(inds)) < min(npos, 6000)
        s = np.where(y, npos / y.sum(), nneg / (~y).sum())

        base = np.fromfile(f, '<f4')
        m_primary = (roc_auc_score(y, base[inds], sample_weight=s),
                     average_precision_score(y, base[inds], sample_weight=s))

        bgr = cv2.cvtColor(b, cv2.COLOR_RGB2BGR)
        boxes = detect(sess, bgr)
        heat = np.zeros((h, w), np.float32)
        for fx, fy, fw, fh, cf in boxes:
            x0 = int(np.clip((fx - fw / 2) * w, 0, w - 1))
            x1 = int(np.clip(np.ceil((fx + fw / 2) * w), 0, w))
            y0 = int(np.clip((fy - fh / 2) * h, 0, h - 1))
            y1 = int(np.clip(np.ceil((fy + fh / 2) * h), 0, h))
            if x1 > x0 and y1 > y0:
                heat[y0:y1, x0:x1] = np.maximum(heat[y0:y1, x0:x1], cf)
        m_glow = (roc_auc_score(y, heat.ravel()[inds], sample_weight=s),
                  average_precision_score(y, heat.ravel()[inds], sample_weight=s))

        # boxes -> попадания в правки пользователя
        hit = 0
        in_skin = 0
        for fx, fy, fw, fh, cf in boxes:
            px = int(np.clip(fx * w, 0, w - 1))
            py = int(np.clip(fy * h, 0, h - 1))
            if pos[py, px]:
                hit += 1
            if skin[py, px]:
                in_skin += 1
        # покрытие: сколько участков правки накрыто хоть одним box
        covered = np.zeros((h, w), bool)
        for fx, fy, fw, fh, cf in boxes:
            x0 = int(np.clip((fx - fw / 2) * w, 0, w - 1))
            x1 = int(np.clip(np.ceil((fx + fw / 2) * w), 0, w))
            y0 = int(np.clip((fy - fh / 2) * h, 0, h - 1))
            y1 = int(np.clip(np.ceil((fy + fh / 2) * h), 0, h))
            if x1 > x0 and y1 > y0:
                covered[y0:y1, x0:x1] = True
        n, lab = cv2.connectedComponents(pos.astype(np.uint8), connectivity=8)
        ncomp = 0
        hitcomp = 0
        for k in range(1, n):
            area = int((lab == k).sum())
            if area < 8:
                continue
            ncomp += 1
            if covered[lab == k].any():
                hitcomp += 1
        row = dict(id=i, primary_auc=float(m_primary[0]), primary_ap=float(m_primary[1]),
                   glow_auc=float(m_glow[0]), glow_ap=float(m_glow[1]),
                   boxes=len(boxes), box_precision=float(hit / max(len(boxes), 1)),
                   box_in_skin=float(in_skin / max(len(boxes), 1)),
                   comp_recall=float(hitcomp / max(ncomp, 1)), comps=ncomp)
        rows.append(row)
        print('{i}: основной AUC={pa:.3f} AP={pb:.3f} | Glowlytics AUC={ga:.3f} AP={gb:.3f} '
              '| boxes={n} точность={pr:.2f} в коже={sk:.2f} покрытие участков={cr:.2f}'.format(
                  i=i, pa=row['primary_auc'], pb=row['primary_ap'], ga=row['glow_auc'], gb=row['glow_ap'],
                  n=row['boxes'], pr=row['box_precision'], sk=row['box_in_skin'], cr=row['comp_recall']),
              flush=True)
    if rows:
        avg = {k: float(np.mean([r[k] for r in rows])) for k in rows[0] if k != 'id'}
        print('СРЕДНЕЕ:', json.dumps(avg, indent=1, ensure_ascii=False))
        (a.work / 'glowlytics.json').write_text(json.dumps(rows, indent=1, ensure_ascii=False))


if __name__ == '__main__':
    main()
