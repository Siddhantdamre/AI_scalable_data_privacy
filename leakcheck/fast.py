"""DP-SGD for a one-hidden-layer network in plain NumPy, fast enough for thousands of private runs on a laptop.

Per-row gradient norms of a small network have a closed form, so nothing is stored per row.
`tests/test_patient.py` checks one step against ordinary autograd.
"""
import numpy as np
from scipy.special import expit
from scipy.stats import rankdata

HIDDEN = 32


def roc_auc(y, score):
    pos = y > 0
    return float((rankdata(score)[pos].mean() - (pos.sum() + 1) / 2) / (~pos).sum())


def start(d, rng):
    return [(rng.normal(size=(d, HIDDEN)) / np.sqrt(d)).astype(np.float32), np.zeros(HIDDEN, np.float32),
            (rng.normal(size=HIDDEN) / np.sqrt(HIDDEN)).astype(np.float32), np.float32(0)]


def predict(p, x):
    return np.tanh(x @ p[0] + p[1]) @ p[2] + p[3]


def summed_gradient(p, x, y, weight, clip):
    """Sum over rows of weight * clip(gradient). clip=None leaves gradients alone."""
    h = np.tanh(x @ p[0] + p[1])
    e = expit(h @ p[2] + p[3]) - y                      # derivative of the loss at the output
    back = (e[:, None] * p[2]) * (1 - h * h)
    f = weight
    if clip is not None:
        norm = np.sqrt((back ** 2).sum(1) * ((x ** 2).sum(1) + 1) + e ** 2 * ((h ** 2).sum(1) + 1))
        f = weight * np.minimum(1, clip / np.maximum(norm, 1e-12))
    back, e = back * f[:, None], e * f
    return [x.T @ back, back.sum(0), h.T @ e, e.sum()]


def patient_gradient(p, x, y, owner, clip, weight=1.0):
    """Average each patient's row gradients, clip the average, then sum over patients with the
    given weight for each. Rows must be sorted by owner."""
    first = np.flatnonzero(np.r_[True, owner[1:] != owner[:-1]])
    count = np.diff(np.r_[first, len(owner)])
    h = np.tanh(x @ p[0] + p[1])
    e = expit(h @ p[2] + p[3]) - y
    back = (e[:, None] * p[2]) * (1 - h * h)
    # |sum of gradients|^2 = sum over pairs of rows of their inner products, which factor layer by layer.
    square = (back ** 2).sum(1) * ((x ** 2).sum(1) + 1) + e ** 2 * ((h ** 2).sum(1) + 1)
    square = square[first]
    for j in np.flatnonzero(count > 1):
        i = slice(first[j], first[j] + count[j])
        b, xi, hi, ei = back[i], x[i], h[i], e[i]
        square[j] = np.vdot(b @ b.T, xi @ xi.T + 1) + ei @ (hi @ (hi.T @ ei)) + ei.sum() ** 2
    norm = np.sqrt(np.maximum(square, 0)) / count
    f = np.repeat(weight * np.minimum(1, clip / np.maximum(norm, 1e-12)) / count, count).astype(np.float32)
    back, e = back * f[:, None], e * f
    return [x.T @ back, back.sum(0), h.T @ e, e.sum()]


def train(x, y, seed, rate, steps, lr, clip=1.0, sigma=0.0, weight=None, owner=None, pick=None):
    """weight: one number per row. owner: patient of each row, for whole-patient sampling (equal weight within a patient).
    pick: a sampled patient contributes only this many of their rows, drawn afresh each time."""
    rng = np.random.default_rng(seed)
    p = start(x.shape[1], rng)
    weight = np.ones(len(x), np.float32) if weight is None else weight.astype(np.float32)
    if owner is not None:
        order = np.argsort(owner, kind="stable")
        x, y = x[order], y[order]
        _, first, owner = np.unique(owner[order], return_index=True, return_inverse=True)
        weight, people = weight[order][first], len(first)
    size = rate * weight.sum()
    c = clip or 1.0
    for _ in range(steps):
        if owner is not None:
            joins = rng.random(people) < rate
            i = np.flatnonzero(joins[owner])
            if pick and len(i):
                i = i[np.lexsort((rng.random(len(i)), owner[i]))]
                first = np.flatnonzero(np.r_[True, owner[i][1:] != owner[i][:-1]])
                i = i[np.arange(len(i)) - np.repeat(first, np.diff(np.r_[first, len(i)])) < pick]
            g = patient_gradient(p, x[i], y[i], owner[i], clip, weight[joins]) if len(i) else [0] * 4
        else:
            i = np.flatnonzero(rng.random(len(x)) < rate)
            g = summed_gradient(p, x[i], y[i], weight[i], clip)
        for k in range(4):
            noise = rng.normal(size=np.shape(p[k])) * sigma * c if sigma else 0
            p[k] = np.float32(p[k] - lr / c * (g[k] + noise) / size)
    return p
