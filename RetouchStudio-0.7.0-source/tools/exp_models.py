"""Сравнение моделей детектора пятен на 39 парах с метками.

Главное сравнение — на ОДИНАКОВОЙ операционной точке: у всех моделей
подбирается порог, дающий одинаковую долю ложных срабатываний (как у базовой),
и только потом сравнивается полнота. Это честнее, чем сравнивать один AUC.

Стратегии:
  * базовые веса релиза 0.6.2 (без обучения);
  * поправка к базовым весам (методика 0.6.2), обученная на всех парах;
  * модель с нуля на всех парах;
  * модель с нуля на старых парах (1..37);
  * модель с нуля на новых парах (38..44).

Проверка — фото-непересекающаяся кросс-валидация: для каждого фолда модель
обучается на остальных кадрах и проверяется на отложенном.

Запуск:
    python3 tools/exp_models.py WORK BASE_RS [--folds 4] [--neg 6000] [--save out.json]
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


def weights_of(path):
    text = Path(path).read_text()
    w = np.fromstring(re.search(r'W: \[f32; 29\] = \[(.*?)\]', text, re.S)[1], sep=',')
    b = float(re.search(r'BIAS: f32 = ([\d.-]+)', text)[1])
    return w, b


def load(work):
    frames = []
    for p in sorted(work.glob('*.npz')):
        i = int(p.stem)
        z = np.load(p)
        frames.append(dict(i=i, x=z['x'], y=z['y'], base=z['base'], s=z['s'], inds=z['inds']))
    return frames


def auc_ap(f, score):
    y, s = f['y'], f['s']
    return roc_auc_score(y, score, sample_weight=s), average_precision_score(y, score, sample_weight=s)


def threshold_at_fpr(f, score, fpr):
    neg = score[~f['y']]
    if len(neg) == 0:
        return np.inf
    return float(np.quantile(neg, 1.0 - fpr))


def tpr_at(f, score, thr):
    return float((score[f['y']] > thr).mean())


def pool(frames, neg_per_frame, old_weight=1.0):
    xs, ys, sw = [], [], []
    for f in frames:
        pos = np.flatnonzero(f['y'])
        neg = np.flatnonzero(~f['y'])
        if len(neg) > neg_per_frame:
            neg = np.random.default_rng(7).choice(neg, neg_per_frame, replace=False)
        idx = np.r_[pos, neg]
        xs.append(f['x'][idx])
        ys.append(f['y'][idx])
        w = np.where(f['y'][idx], .45/max(pos.sum(), 1), .55/max(len(neg), 1))
        w = w * (old_weight if f['i'] not in NEW else 1.0)
        sw.append(w * len(idx))
    X = np.concatenate(xs)
    Y = np.concatenate(ys)
    W = np.concatenate(sw)
    W *= len(Y)/W.sum()
    return X, Y, W


def fit_scratch(frames, c, neg_per_frame, old_weight=1.0):
    X, Y, W = pool(frames, neg_per_frame, old_weight)
    d = np.maximum(X.std(0), 0.001)
    m = LogisticRegression(C=c, max_iter=120, tol=1e-4)
    m.fit(X/d, Y, sample_weight=W)
    return m.coef_[0]/d


def fit_correction(frames, level, neg_per_frame):
    """Поправка к базовому логиту: обучаем [x/d, base] -> сдвиг весов."""
    xs, ys, bs, sw = [], [], [], []
    for f in frames:
        pos = np.flatnonzero(f['y'])
        neg = np.flatnonzero(~f['y'])
        if len(neg) > neg_per_frame:
            neg = np.random.default_rng(7).choice(neg, neg_per_frame, replace=False)
        idx = np.r_[pos, neg]
        xs.append(f['x'][idx]); bs.append(f['base'][idx]); ys.append(f['y'][idx])
        w = np.where(f['y'][idx], .45/max(pos.sum(), 1), .55/max(len(neg), 1))
        sw.append(w * len(idx))
    X = np.concatenate(xs); B = np.concatenate(bs); Y = np.concatenate(ys); W = np.concatenate(sw)
    W *= len(Y)/W.sum()
    d = np.maximum(X.std(0), 0.001)
    m = LogisticRegression(C=.015, max_iter=120, tol=1e-4)
    m.fit(np.c_[X/d, B], Y, sample_weight=W)
    return level * m.coef_[0, :29]/d


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('work', type=Path)
    ap.add_argument('baseline', type=Path)
    ap.add_argument('--folds', type=int, default=4)
    ap.add_argument('--neg', type=int, default=6000)
    ap.add_argument('--save', default='')
    a = ap.parse_args()
    frames = load(a.work)
    old = [f for f in frames if f['i'] not in NEW]
    new = [f for f in frames if f['i'] in NEW]
    print(f'пар с метками: {len(frames)} (старых {len(old)}, новых {len(new)})', flush=True)

    def base_stats(group):
        fpr = float(np.mean([(f['base'][~f['y']] > TAU).mean() for f in group]))
        tpr = float(np.mean([tpr_at(f, f['base'], TAU) for f in group]))
        auc = float(np.mean([auc_ap(f, f['base'])[0] for f in group]))
        ap = float(np.mean([auc_ap(f, f['base'])[1] for f in group]))
        return fpr, tpr, auc, ap

    fpr_all, tpr_all, auc_all, ap_all = base_stats(frames)
    print(f'база 0.6.2 (порог {TAU}): FPR={fpr_all:.4f} TPR={tpr_all:.3f} AUC={auc_all:.4f} AP={ap_all:.4f}', flush=True)
    for name, group in (('старые', old), ('новые', new)):
        f_, t_, a_, p_ = base_stats(group)
        print(f'   {name}: FPR={f_:.4f} TPR={t_:.3f} AUC={a_:.4f} AP={p_:.4f}', flush=True)

    out = {}

    def collect(name, scores):
        rows = []
        for f in frames:
            s = scores[f['i']]
            thr = threshold_at_fpr(f, s, fpr_all)
            rows.append(dict(i=f['i'], tpr=tpr_at(f, s, thr),
                             auc=auc_ap(f, s)[0], ap=auc_ap(f, s)[1]))
        groups = {'все': rows,
                  'старые': [r for r in rows if r['i'] not in NEW],
                  'новые': [r for r in rows if r['i'] in NEW]}
        for label, sel in groups.items():
            print(f'  {name} [{label}]: TPR={np.mean([r["tpr"] for r in sel]):.3f} '
                  f'AUC={np.mean([r["auc"] for r in sel]):.4f} AP={np.mean([r["ap"] for r in sel]):.4f}', flush=True)
        out[name] = {label: {k: float(np.mean([r[k] for r in sel])) for k in ('tpr', 'auc', 'ap')}
                     for label, sel in groups.items()}
        out[name]['per_frame'] = rows

    order = sorted(frames, key=lambda f: f['i'])
    folds = [order[k::a.folds] for k in range(a.folds)]
    scores_by = {}
    for k in range(a.folds):
        va = folds[k]
        tr = [f for j, g in enumerate(folds) if j != k for f in g]
        tr_old = [f for f in tr if f['i'] not in NEW]
        for name, fit, pool_frames in (
                ('с нуля (все, вес старых x3)', lambda: fit_scratch(tr, 1., a.neg, 3.), tr),
                ('с нуля (все, вес старых x8)', lambda: fit_scratch(tr, 1., a.neg, 8.), tr),
                ('с нуля (все пары)', lambda: fit_scratch(tr, 1., a.neg), tr),
                ('с нуля (старые пары)', lambda: fit_scratch(tr_old, 1., a.neg), tr_old)):
            d = fit()
            for f in va:
                scores_by.setdefault(name, {})[f['i']] = f['x']@d
        print(f'фолд {k+1}/{a.folds} готов', flush=True)

    print()
    collect('база 0.6.2', {f['i']: f['base'] for f in frames})
    for name in ('с нуля (все, вес старых x3)', 'с нуля (все, вес старых x8)',
                   'с нуля (все пары)', 'с нуля (старые пары)'):
        collect(name, scores_by[name])

    scores = {}
    for f in new:
        tr = [g for g in new if g['i'] != f['i']]
        d = fit_scratch(tr, 1., a.neg)
        scores[f['i']] = f['x']@d
    print()
    for f in frames:
        if f['i'] not in scores:
            scores[f['i']] = f['base']
    collect('с нуля (только новые, LOO)', scores)

    if a.save:
        Path(a.save).write_text(json.dumps(out, indent=1, ensure_ascii=False, default=float))
        print('сохранено в', a.save)


if __name__ == '__main__':
    main()
