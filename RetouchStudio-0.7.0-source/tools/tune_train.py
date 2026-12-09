"""Подбор схемы обучения: веса примеров, жёсткость, набор признаков."""
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score

DATA = Path("/workspace/work/pd2")


def load(ids):
    return {i: np.load(DATA / ("F%d.npz" % i)) for i in ids}


def XY(D, ids, fx):
    X = np.concatenate([np.concatenate([fx(D[n]["P"]), fx(D[n]["N"])]) for n in ids])
    Y = np.concatenate([np.r_[np.ones(len(D[n]["P"])), np.zeros(len(D[n]["N"]))] for n in ids])
    wt = np.concatenate([np.r_[np.full(len(D[n]["P"]), 1.0 / max(len(D[n]["P"]), 1)), np.full(len(D[n]["N"]), 1.0 / len(D[n]["N"]))] for n in ids])
    return X, Y, wt


def relu(F):
    d = F[:, :9]
    return np.concatenate([F, np.maximum(d, 0), np.maximum(-d, 0)], 1)


ids = sorted(int(p.stem[1:]) for p in DATA.glob("F*.npz"))
test = [i for k, i in enumerate(ids) if k % 6 == 2]
train = [i for i in ids if i not in test]
D = load(ids)
best = None
for name, fx in (("linear", lambda F: F), ("linear+relu", relu)):
    for use_w in (False, True):
        for C in (0.05, 0.15, 0.3, 1.0, 4.0):
            X, Y, wt = XY(D, train, fx)
            Xt, Yt, _ = XY(D, test, fx)
            mu = X.mean(0)
            sd = X.std(0) + 1e-6
            kw = dict(C=C, max_iter=2000, class_weight="balanced")
            m = LogisticRegression(**kw).fit((X - mu) / sd, Y, sample_weight=wt if use_w else None)
            s = m.decision_function((Xt - mu) / sd)
            auc = roc_auc_score(Yt, s)
            ap = average_precision_score(Yt, s)
            print("%-12s w=%-5s C=%-5s AUC %.4f AP %.4f" % (name, use_w, C, auc, ap))
            if best is None or auc > best[0]:
                best = (auc, ap, name, use_w, C)
print("ЛУЧШЕЕ:", best)
