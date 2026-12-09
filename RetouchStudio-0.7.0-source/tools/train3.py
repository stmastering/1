"""Обучение детектора дефектов на парах «до/после» пользователя.

Разметка: положительные — пиксели, изменённые ретушью пользователя;
отрицательные — кожа в стороне от правок.
Веса экспортируются в src/lesion_model.rs в том же формате, что читает движок:
  W[0..9]  — линейные веса по DoG (3 сигмы x 3 канала),
  W[9],W[10] — контекст (blur(Y,15), blur(R-G,15)),
  W[11..20], W[20..29] — ReLU-части ReLU(+d) и ReLU(-d).
"""
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score

DATA = Path("/workspace/work/pd2")
OUT = Path("/workspace/work/portrait-retoucher/src/lesion_model.rs")


def load_ids():
    return sorted(int(p.stem[1:]) for p in DATA.glob("F*.npz"))


def XY(ids, fx):
    D = {i: np.load(DATA / ("F%d.npz" % i)) for i in ids}
    X = np.concatenate([np.concatenate([fx(D[n]["P"]), fx(D[n]["N"])]) for n in ids])
    Y = np.concatenate([np.r_[np.ones(len(D[n]["P"])), np.zeros(len(D[n]["N"]))] for n in ids])
    wt = np.concatenate([np.r_[np.full(len(D[n]["P"]), 1.0 / max(len(D[n]["P"]), 1)), np.full(len(D[n]["N"]), 1.0 / len(D[n]["N"]))] for n in ids])
    return X, Y, wt


def relu(F):
    d = F[:, :9]
    return np.concatenate([F, np.maximum(d, 0), np.maximum(-d, 0)], 1)


def main():
    ids = load_ids()
    test = [i for k, i in enumerate(ids) if k % 6 == 2]
    train = [i for i in ids if i not in test]
    print("всех пар:", len(ids), "| обучение:", len(train), "| проверка:", test)
    best = None
    for name, fx in (("linear", lambda F: F), ("linear+relu", relu)):
        X, Y, wt = XY(train, fx)
        Xt, Yt, _ = XY(test, fx)
        mu = X.mean(0)
        sd = X.std(0) + 1e-6
        m = LogisticRegression(C=4.0, max_iter=2000, class_weight="balanced").fit((X - mu) / sd, Y, sample_weight=wt)
        s = m.decision_function((Xt - mu) / sd)
        auc = roc_auc_score(Yt, s)
        ap = average_precision_score(Yt, s)
        print("%-14s held-out AUC %.4f  AP %.4f  (pos rate %.3f)" % (name, auc, ap, Yt.mean()))
        if best is None or auc > best[0]:
            best = (auc, fx, name)
    auc, fx, name = best
    print("выбрана схема:", name, "AUC %.4f" % auc)

    X, Y, wt = XY(ids, fx)
    mu = X.mean(0)
    sd = X.std(0) + 1e-6
    m = LogisticRegression(C=4.0, max_iter=3000, class_weight="balanced").fit((X - mu) / sd, Y, sample_weight=wt)
    w = m.coef_[0] / sd
    b = float(m.intercept_[0] - np.sum(m.coef_[0] * mu / sd))
    src = ["//! Learned lesion scorer (logistic regression on multi-scale DoG features + ReLU parts),",
           "//! trained on the user's own before/after retouching pairs (37 pairs).",
           "//! Feature layout: 9 DoG (sigma in SIG x channel R,G,B; DoG = blur(s)-blur(3s)), then blur(Y,15), blur(R-G,15), then max(d,0) x9, max(-d,0) x9.",
           "pub const SIG: [f32; 3] = [1.2, 2.5, 5.0];",
           "pub const W: [f32; %d] = [%s];" % (len(w), ", ".join("%.5f" % x for x in w)),
           "pub const BIAS: f32 = %.5f;" % b]
    OUT.write_text("\n".join(src) + "\n")
    print("записано:", OUT, "| весов:", len(w), "| bias %.5f" % b)


if __name__ == "__main__":
    main()
