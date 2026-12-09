"""Переобучение детектора пятен на парах «до/после» (методика 0.6.2, расширенная).

Использование:
    python tools/calibrate_pairs07.py PAIRS WORK CLI BASELINE_RS \
        [--holdout 4,8,12,16,20,38,39,41,42,44] [--candidates a.rs,b.rs]

PAIRS — папка с парами "before (N).jpg" / "after (N).jpg".
WORK  — папка для диагностики (её нельзя публиковать).
CLI   — собранный retouch-cli (в нём должен быть текущий базовый вес).
BASELINE_RS — src/lesion_model.rs базовой сборки: из него берутся веса для
проверки, что признаки в Python совпадают с признаками в Rust.

Скрипт никогда не правит исходники сам: он только пишет кандидата в
WORK/candidate.txt и отчёт WORK/metrics.json.

Метки — прокси локальных правок пользователя, а не разметка акне.
"""
import argparse
import json
import os
import re
import subprocess
from pathlib import Path

import cv2
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

from calibrate_pairs04 import blur, labels, read_rgb

TAU = 2.42  # Heal 45%: 2.35 - 1.4*(.45-.50)
LEVELS = (0.12, 0.25, 0.45, 0.70, 1.0)
DEFAULT_HOLDOUT = (4, 8, 12, 16, 20, 38, 39, 41, 42, 44)


def weights_of(path):
    text = Path(path).read_text()
    w = np.fromstring(re.search(r'W: \[f32; 29\] = \[(.*?)\]', text, re.S)[1], sep=',')
    b = float(re.search(r'BIAS: f32 = ([\d.-]+)', text)[1])
    return w, b


def extract(pairs, work, cli, w0, b0):
    frames = []
    for path in sorted(pairs.glob('before (*.jpg'), key=lambda p: int(p.stem.split('(')[1][:-1])):
        i = int(path.stem.split('(')[1][:-1])
        cache = a_cache(work, i)
        if cache.exists():
            z = np.load(cache)
            frames.append((i, z['x'], z['y'], z['base'], z['s'], z['inds']))
            continue
        p = work / str(i)
        f = p.with_suffix('.f')
        skin_file = p.with_suffix('.f.skin')
        log = p.with_suffix('.log')
        orig = work / f'{i}_orig.png'
        if not (f.exists() and skin_file.exists() and log.exists() and orig.exists()):
            log.write_text(subprocess.check_output([cli, path, p, '.45', '0', '0'], text=True,
                env=dict(os.environ, HEAL_PASSES='1', HEAL_F_FILE=str(f), RETOUCH_MEDIAPIPE='0')))
        if not skin_file.exists():
            print(f'{i}: нет маски кожи (лицо не найдено?)'); continue
        b = read_rgb(orig)
        a = read_rgb(pairs / f'after ({i}).jpg')
        if a.shape != b.shape:
            # CLI работает по превью, ручная ретушь — в полном разрешении:
            # приводим «после» к тому же масштабу, иначе метки не совпали бы.
            a = cv2.resize(a, (b.shape[1], b.shape[0]), interpolation=cv2.INTER_AREA)
        h, w = b.shape[:2]
        skin = np.fromfile(skin_file, np.uint8).reshape(h, w) > 175
        try:
            pos, neg = labels(b, a, skin)
        except ValueError as e:
            print(f'{i}: {e}'); continue
        masks = [np.flatnonzero(z) for z in (pos, neg)]
        npos, nneg = map(len, masks)
        print(f'{i}: пикселей правки {npos}, стабильной кожи {nneg}', flush=True)
        if min(npos, nneg) < 20:
            print(f'{i}: слишком мало меток'); continue
        cv2.imwrite(str(p.with_suffix('.labels.png')), pos.astype(np.uint8)*255+neg.astype(np.uint8)*127)
        rng = np.random.default_rng(4200+i)
        inds = np.r_[*[rng.choice(z, min(n, m), replace=False) for z, n, m in zip(masks, (npos, nneg), (6000, 28000))]]
        y = np.arange(len(inds)) < min(npos, 6000)
        s = np.where(y, npos/y.sum(), nneg/(~y).sum())
        k = max(.01, float(re.search(r'scale ([\d.]+)', log.read_text())[1]) / 1713.)
        r, g, bb = (b.astype(np.float32)/255).transpose(2, 0, 1)
        x = np.stack([(blur(ch, max(sig*k, .8)) - blur(ch, max(3*sig*k, 2.4))).ravel()[inds]
                      for sig in (1.2, 2.5, 5.) for ch in (r, g, bb)], axis=1)
        sc = max(15*k, 4)
        x = np.c_[x, blur(.299*r+.587*g+.114*bb, sc).ravel()[inds], blur(r-g, sc).ravel()[inds],
                  np.maximum(x, 0), np.maximum(-x, 0)]
        base = np.fromfile(f, '<f4')[inds]
        err = np.quantile(np.abs(base - x@w0 - b0), .95)
        if err > .10:
            raise ValueError(f'{i}: признаки Python и Rust расходятся (p95 = {err:.3f})')
        frames.append((i, x, y, base, s, inds))
        # кэш признаков: дальше эксперименты считаются за секунды
        np.savez_compressed(cache, x=x, y=y, base=base, s=s, inds=inds)
    return frames


def a_cache(work, i):
    return work / f'{i}.npz'


def metrics(f, score):
    _, _, y, _, s, _ = f
    return np.array([roc_auc_score(y, score, sample_weight=s),
                     average_precision_score(y, score, sample_weight=s),
                     (score[y] > TAU).mean(), (score[~y] > TAU).mean()])


def fit_correction(frames, level):
    """Поправка к базовому логиту (подход 0.6.2): учим только сдвиг."""
    x, y, base = [np.concatenate([f[j] for f in frames]) for j in (1, 2, 3)]
    sample = np.concatenate([np.where(f[2], .45/f[2].sum(), .55/(~f[2]).sum()) for f in frames])
    sample *= len(x)/sample.sum()
    d = np.maximum(x.std(0), 0.001)
    model = LogisticRegression(C=.015, max_iter=220, tol=1e-5)
    model.fit(np.c_[x/d, base], y, sample_weight=sample)
    return level * model.coef_[0, :29]/d


def fit_scratch(frames, level, c):
    """Новая модель с нуля по тем же признакам."""
    x, y = [np.concatenate([f[j] for f in frames]) for j in (1, 2)]
    sample = np.concatenate([np.where(f[2], .45/f[2].sum(), .55/(~f[2]).sum()) for f in frames])
    sample *= len(x)/sample.sum()
    d = np.maximum(x.std(0), 0.001)
    model = LogisticRegression(C=c, max_iter=400, tol=1e-5)
    model.fit(x/d, y, sample_weight=sample)
    return level * model.coef_[0]/d


def calibrate(frames, d):
    neg = [f[3][~f[2]] for f in frames]
    prev = np.mean([np.mean(z > TAU) for z in neg])
    after = np.concatenate([z + f[1][~f[2]]@d for f, z in zip(frames, neg)])
    order = np.argsort(after)
    rates = np.concatenate([np.full(len(z), 1/len(z)) for z in neg])[order]
    j = np.searchsorted(np.cumsum(rates), (1-prev)*len(frames)).clip(0, len(after)-1)
    return TAU - after[order[j]]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('pairs', type=Path)
    ap.add_argument('work', type=Path)
    ap.add_argument('cli', type=Path)
    ap.add_argument('baseline', type=Path)
    ap.add_argument('--holdout', default=','.join(str(i) for i in DEFAULT_HOLDOUT))
    ap.add_argument('--candidates', default='')
    a = ap.parse_args()
    cv2.setNumThreads(2)
    a.work.mkdir(parents=True, exist_ok=True)
    hold = {int(v) for v in a.holdout.split(',') if v.strip()}
    w, b = weights_of(a.baseline)
    frames = extract(a.pairs, a.work, a.cli.resolve(), w, b)
    train = [f for f in frames if f[0] not in hold]
    holdf = [f for f in frames if f[0] in hold]
    print('обучение:', [f[0] for f in train])
    print('отложено:', [f[0] for f in holdf])
    if len(train) < 8 or len(holdf) < 4:
        raise SystemExit('Недостаточно пар с метками')

    base_mean = np.mean([metrics(f, f[3]) for f in train], axis=0)
    print('базовые веса (обучение): AUC, AP, доля попаданий, доля ложных:', base_mean)

    # --- кандидаты из файлов: считаем метрики тех же кадров
    report = {}
    for path in [p for p in a.candidates.split(',') if p.strip()]:
        cw, cb = weights_of(path)
        for label, group in (('обучение', train), ('отложенные', holdf)):
            m = np.mean([metrics(f, f[1]@cw + cb) for f in group], axis=0)
            print(f'{Path(path).name} [{label}]: AUC={m[0]:.4f} AP={m[1]:.4f} верно={m[2]:.3f} ложно={m[3]:.3f}')
            report.setdefault(Path(path).name, {})[label] = m.tolist()

    # --- подбор поправки: четыре непересекающихся по фото folds на обучении
    acc = {v: [] for v in LEVELS}
    for j in range(4):
        tr = [f for k, f in enumerate(train) if k % 4 != j]
        va = [f for k, f in enumerate(train) if k % 4 == j]
        d = fit_correction(tr, 1.)
        for level in LEVELS:
            dd = d*level
            shift = calibrate(tr, dd)
            acc[level].extend(metrics(f, f[3] + f[1]@dd + shift) for f in va)
    means = {l: np.mean(m, 0) for l, m in acc.items()}
    for l, m in means.items():
        print('CV поправка', l, m)
    good = [l for l, m in means.items() if m[0] > base_mean[0] and m[2] > base_mean[2] and m[3] <= base_mean[3]*1.12]
    level = max(good or LEVELS, key=lambda l: means[l][1])
    d = fit_correction(train, level)
    db = calibrate(train, d)

    # --- та же процедура, но модель с нуля
    best_scratch = None
    for c in (.05, .2, 1., 4.):
        accs = []
        for j in range(4):
            tr = [f for k, f in enumerate(train) if k % 4 != j]
            va = [f for k, f in enumerate(train) if k % 4 == j]
            ds = fit_scratch(tr, 1., c)
            sh = calibrate(tr, ds)
            accs.extend(metrics(f, f[1]@ds + sh) for f in va)
        m = np.mean(accs, 0)
        print('CV с нуля C=', c, m)
        if m[0] > base_mean[0] and m[2] > base_mean[2] and m[3] <= base_mean[3]*1.12:
            if best_scratch is None or m[1] > best_scratch[1]:
                best_scratch = (c, m)

    # --- проверка на отложенных кадрах
    both = []
    for f in holdf:
        pair = np.stack([metrics(f, f[3]), metrics(f, f[3] + f[1]@d + db)])
        both.append(pair)
        print('отложенный', f[0], pair.tolist())
    avg = np.mean(both, 0)
    print('отложенные (среднее):', avg)
    passed = bool(good and avg[1, 0] > avg[0, 0] and avg[1, 1] > avg[0, 1]
                  and avg[1, 2] > avg[0, 2] and avg[1, 3] <= avg[0, 3]*1.15)
    (a.work/'metrics.json').write_text(json.dumps(
        dict(level=level, train=[f[0] for f in train], hold=[f[0] for f in holdf],
             locked=avg.tolist(), passed=passed, candidates=report), indent=2, ensure_ascii=False))
    if passed:
        (a.work/'candidate.txt').write_text(
            'pub const W: [f32; 29] = [' + ', '.join(f'{z:.6f}' for z in w+d) + '];\n'
            f'pub const BIAS: f32 = {b+db:.6f};\n')
        print('кандидат записан в', a.work/'candidate.txt')
    else:
        (a.work/'candidate.txt').unlink(missing_ok=True)
        print('кандидат не прошёл проверку на отложенных кадрах')
    if best_scratch:
        c, m = best_scratch
        ds = fit_scratch(train, 1., c)
        sh = calibrate(train, ds)
        hold_s = np.mean([metrics(f, f[1]@ds + sh) for f in holdf], axis=0)
        print('кандидат с нуля C=', c, 'отложенные:', hold_s)
        if hold_s[0] > avg[1, 0] and hold_s[1] > avg[1, 1]:
            (a.work/'candidate_scratch.txt').write_text(
                'pub const W: [f32; 29] = [' + ', '.join(f'{z:.6f}' for z in ds) + '];\n'
                f'pub const BIAS: f32 = {sh:.6f};\n')
            print('кандидат с нуля записан в', a.work/'candidate_scratch.txt')


if __name__ == '__main__':
    main()
