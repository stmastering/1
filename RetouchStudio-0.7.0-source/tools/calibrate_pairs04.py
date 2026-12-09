"""Validate/fine-tune the original lesion scorer on aligned JPEG before/after pairs.

Usage: python tools/calibrate_pairs04.py PAIRS WORK /path/to/retouch-cli
Requires numpy, opencv-python-headless, scikit-learn. Set ORT_DYLIB_PATH on Linux.
Exports candidate Rust constants only if both held-out AUC and AP improve.
The labels are proxies for local user edits, not manual blemish segmentation.
"""
import os
import re
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score


def blur(a, s):
    border = cv2.BORDER_REPLICATE
    if s < 2.5:
        n = 2 * int(np.ceil(3 * s)) + 1
        return cv2.GaussianBlur(a, (n, n), s, borderType=border)
    lo = int(np.sqrt(4 * s * s + 1))
    if lo % 2 == 0:
        lo -= 1
    m = round((12*s*s - 3*lo*lo - 12*lo - 9) / (-4*lo - 4))
    for i in range(3):
        k = lo if i < m else lo + 2
        a = cv2.blur(a, (k, k), borderType=border)
    return a


def labels(before, after, skin):
    h, w = skin.shape
    g = [cv2.cvtColor(z, cv2.COLOR_RGB2GRAY).astype(np.float32) for z in (before, after)]
    shift, response = cv2.phaseCorrelate(*g, cv2.createHanningWindow((w, h), cv2.CV_32F))
    if response < .35 or max(map(abs, shift)) > 2:
        raise ValueError(f'Frames do not match reliably: {shift}, {response:.2f}')
    if max(map(abs, shift)) > .35:
        mat = np.array([[1, 0, -shift[0]], [0, 1, -shift[1]]], np.float32)
        after = cv2.warpAffine(after, mat, (w, h), borderMode=cv2.BORDER_REPLICATE)
    diff = after.astype('float32') - before
    # Remove broad exposure/color decisions; retain spatially coherent local changes.
    local = blur(diff, 1.2) - blur(diff, 24.)
    mag = np.max(np.abs(local), axis=-1)
    tighter = cv2.erode(skin.astype('uint8'), np.ones((5, 5), np.uint8)).astype(bool)
    strong = (mag > 8.0) & tighter
    near = cv2.dilate((mag > 4).astype('uint8'), np.ones((15, 15), np.uint8)).astype(bool)
    _, ll, stats, _ = cv2.connectedComponentsWithStats(strong.astype('uint8'), connectivity=8)
    sel = np.flatnonzero((stats[:, 4] >= 8) & (stats[:, 4] <= 1600))
    return np.isin(ll, sel[sel != 0]), tighter & ~near


def read_rgb(p):
    return cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)


def extract(pairs, work, cli, weights, bias):
    rng = np.random.default_rng(44)
    result = []
    for p in sorted(pairs.glob('before (*.jpg')):
        i = p.stem.split('(')[-1].rstrip(')')
        a = pairs / f'after ({i}).jpg'
        prefix = work / i
        score = work / f'{i}.f'
        rawmask = work / f'{i}.f.skin'
        log = work / f'{i}.log'
        if not (score.exists() and rawmask.exists() and Path(f'{prefix}_orig.png').exists() and log.exists()):
            txt = subprocess.check_output([cli, p, prefix, '.45', '0', '0'], env=dict(os.environ, HEAL_PASSES='1', HEAL_F_FILE=str(score)), text=True)
            log.write_text(txt)
        if not rawmask.exists():
            print(f'Pair {i}: no face')
            continue
        scale = float(re.search(r'scale ([\d.]+)', log.read_text())[1])
        b = read_rgb(f'{prefix}_orig.png')
        h, w = b.shape[:2]
        a = cv2.resize(read_rgb(a), (w, h), interpolation=cv2.INTER_AREA)
        skin = np.fromfile(rawmask, np.uint8).reshape(h, w) > 175
        try:
            pos, neg = labels(b, a, skin)
        except ValueError as e:
            print(f'Pair {i}: {e}')
            continue
        indexes = [np.flatnonzero(m) for m in (pos, neg)]
        print(f'Pair {i}: local edit / unaffected label pixels {list(map(len, indexes))}')
        if min(map(len, indexes)) < 20:
            continue
        pp, nn = [rng.choice(j, min(7500 if t == 0 else 20000, len(j)), replace=False) for t, j in enumerate(indexes)]
        inds = np.r_[pp, nn]
        b = b.astype('float32') / 255
        r, g, bb = b.transpose(2, 0, 1)
        k = scale / 1713.
        x = np.stack([(blur(ch, max(s*k,.8)) - blur(ch, max(3*s*k,2.4))).ravel()[inds]
                      for s in [1.2, 2.5, 5.] for ch in (r,g,bb)], axis=-1)
        y = (.299*r + .587*g + .114*bb)
        c = max(15*k, 4)
        x = np.c_[x, blur(y,c).ravel()[inds], blur(r-g,c).ravel()[inds], np.maximum(x,0), np.maximum(-x,0)]
        base = np.fromfile(score, '<f4')[inds]
        print(f'Pair {i}: Rust/Python median score error {np.median(np.abs(base - (x @ weights + bias))):.4f}')
        result.append((i, x, np.arange(len(x)) < len(pp), base))
    return result


def fit(groups):
    _, xs, ys, offsets = zip(*groups)
    xs, ys, offsets = np.concatenate(xs), np.concatenate(ys), np.concatenate(offsets)
    mu, sd = xs.mean(0), np.maximum(xs.std(0), 1e-4)
    # Keep the 0.3 model as a prior. This is a deliberately small recalibration.
    model = LogisticRegression(C=0.25, max_iter=500).fit(np.c_[(xs-mu)/sd, offsets], ys)
    # Fixed-size correction; preserve the operating point on unaffected skin.
    delta = 0.22 * model.coef_[0, :-1] / sd
    db = -np.median((xs @ delta)[~ys])
    return delta, db


def evaluate(groups):
    if len(groups) < 3:
        return
    results = []
    for i, x, y, base in groups:
        d, db = fit([a for a in groups if a[0] != i])
        candidate = base + x @ d + db
        result = [roc_auc_score(y, base), roc_auc_score(y, candidate), average_precision_score(y, base), average_precision_score(y, candidate)]
        results.append(result)
        print(f'Held-out {i}: AUC {result[0]:.4f} -> {result[1]:.4f}; AP {result[2]:.4f} -> {result[3]:.4f}')
        print('  Negative labels above default seed score:', [round(np.mean(s[~y] >= 2.5), 4) for s in (base, candidate)])
    v = np.mean(results,0)
    print('Macro-average AUC base/candidate, AP base/candidate:', v)
    if v[1] > v[0] and v[3] > v[2]:
        return fit(groups)


if __name__ == '__main__':
    cv2.setNumThreads(2)
    pairs, work = (Path(i).resolve() for i in sys.argv[1:3])
    script = Path(__file__).resolve().parent
    cli = Path(sys.argv[3]).resolve()
    work.mkdir(exist_ok=True, parents=True)
    source = (script / 'lesion_weights03.txt').read_text()
    weights = np.fromstring(re.search(r'W: \[f32; 29\] = \[(.*?)\]', source, re.S)[1], sep=',')
    bias = float(re.search(r'BIAS: f32 = ([\d.-]+)', source)[1])
    adjustment = evaluate(extract(pairs, work, cli, weights, bias))
    if adjustment is not None:
        dw, db = adjustment
        (work / 'candidate.txt').write_text('pub const W: [f32; 29] = [' + ', '.join(f'{z:.5f}' for z in (weights+dw)) + f'];\npub const BIAS: f32 = {bias+db:.5f};\n')
