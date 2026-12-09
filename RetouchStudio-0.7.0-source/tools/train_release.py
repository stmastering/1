"""Финальное обучение модели детектора пятен и проверка её на всех парах.

Вход: кэш признаков (work/*.npz), собранный calibrate_pairs07.py.
Выход: готовый файл весов Rust + отчёт с метриками.

Запуск:
    python3 tools/train_release.py WORK OUT_RS [--old-weight 3] [--c 1.0]
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

TAU = 2.42
NEW = set(range(38, 45))


def load(work):
    frames = []
    for p in sorted(work.glob('*.npz')):
        i = int(p.stem)
        z = np.load(p)
        frames.append(dict(i=i, x=z['x'], y=z['y'], base=z['base'], s=z['s']))
    return frames


def pool(frames, neg_per_frame, old_weight):
    xs, ys, sw = [], [], []
    for f in frames:
        pos = np.flatnonzero(f['y'])
        neg = np.flatnonzero(~f['y'])
        if len(neg) > neg_per_frame:
            neg = np.random.default_rng(7).choice(neg, neg_per_frame, replace=False)
        idx = np.r_[pos, neg]
        xs.append(f['x'][idx]); ys.append(f['y'][idx])
        w = np.where(f['y'][idx], .45/max(pos.sum(), 1), .55/max(len(neg), 1))
        sw.append(w * (old_weight if f['i'] not in NEW else 1.0) * len(idx))
    X = np.concatenate(xs); Y = np.concatenate(ys); W = np.concatenate(sw)
    W *= len(Y)/W.sum()
    return X, Y, W


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('work', type=Path)
    ap.add_argument('out', type=Path)
    ap.add_argument('--old-weight', type=float, default=3.0)
    ap.add_argument('--c', type=float, default=1.0)
    ap.add_argument('--neg', type=int, default=6000)
    a = ap.parse_args()
    frames = load(a.work)
    X, Y, W = pool(frames, a.neg, a.old_weight)
    d = np.maximum(X.std(0), 0.001)
    m = LogisticRegression(C=a.c, max_iter=300, tol=1e-5)
    m.fit(X/d, Y, sample_weight=W)
    w = m.coef_[0]/d
    # порог, дающий ту же долю ложных срабатываний, что у базовой модели 0.6.2
    fpr_base = float(np.mean([(f['base'][~f['y']] > TAU).mean() for f in frames]))
    negs = np.concatenate([(f['x'][~f['y']]@w) for f in frames])
    thr = float(np.quantile(negs, 1.0 - fpr_base))
    bias = TAU - thr
    rows = []
    for f in frames:
        sc = f['x']@w + bias
        y = f['y']
        rows.append(dict(i=f['i'],
                         auc=roc_auc_score(y, sc, sample_weight=f['s']),
                         ap=average_precision_score(y, sc, sample_weight=f['s']),
                         tpr=float((sc[y] > TAU).mean()),
                         fpr=float((sc[~y] > TAU).mean())))
    def agg(sel):
        return {k: float(np.mean([r[k] for r in sel])) for k in ('auc', 'ap', 'tpr', 'fpr')}
    report = {'all': agg(rows),
              'old': agg([r for r in rows if r['i'] not in NEW]),
              'new': agg([r for r in rows if r['i'] in NEW]),
              'fpr_target': fpr_base, 'old_weight': a.old_weight, 'C': a.c}
    print(json.dumps(report, indent=1, ensure_ascii=False))
    a.out.write_text(
        '//! Альтернативные веса детектора: обучены на 39 парах «до/после»\n'
        '//! пользователя (старые 1..37 + новые 38..44), вес старых пар x%.0f.\n'
        '//! Порог подобран так же, как у весов релиза 0.6.2.\n'
        '//! ВНИМАНИЕ: на старых парах эта модель слабее (см. AUDIT_RU.md).\n'
        'pub const W: [f32; 29] = [' % a.old_weight
        + ', '.join(f'{z:.6f}' for z in w) + '];\n'
        + f'pub const BIAS: f32 = {bias:.6f};\n')
    (a.out.with_suffix('.json')).write_text(json.dumps(dict(report, per_frame=rows), indent=1, ensure_ascii=False))
    print('веса записаны в', a.out)


if __name__ == '__main__':
    main()
