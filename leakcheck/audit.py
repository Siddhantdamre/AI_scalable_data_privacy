"""One-run privacy audit for DP-SGD (Steinke, Nasr & Jagielski, NeurIPS 2023), with gradient canaries.

Idea. Add made-up people ("canaries") to the training data. A coin flip decides whether each one is
really included. After training, guess the coin flips from what the optimizer released. A model that is
(eps, delta)-private keeps those guesses close to coin flips; too many right answers disprove the claim.

Each canary owns one extra weight that nobody else touches, so the noise on that weight is exactly the
noise the optimizer adds, and a thousand canaries fit in one training run.
"""
import numpy as np
import torch
from scipy.stats import binom
from torch import nn

GUESSES = (20, 50, 100, 200, 500, 1000)


def p_value(m, r, v, eps, delta):
    """Chance of v or more correct guesses out of r (m canaries) if training were (eps, delta)-private."""
    if v <= 0:
        return 1.0
    q = 1 / (1 + np.exp(-eps))
    i = np.arange(1, v + 1)
    slack = max(0.0, float(np.max(np.cumsum(binom.pmf(v - i, r, q)) / i)))
    return min(1.0, float(binom.sf(v - 1, r, q)) + slack * delta * 2 * m)


def epsilon_lower_bound(scores, included, delta, confidence=.95, guesses=GUESSES):
    """Largest eps ruled out. Tries several numbers of guesses and pays for each (Bonferroni)."""
    scores, included = np.asarray(scores, float), np.asarray(included, bool)
    m, order = len(scores), np.argsort(scores, kind="stable")
    sizes = [r for r in guesses if r <= m]
    level = (1 - confidence) / len(sizes)
    best = dict(eps=0.0, guesses=0, correct=0)
    for r in sizes:
        v = int(included[order[-(r // 2):]].sum() + (~included[order[:r // 2]]).sum())
        if p_value(m, r, v, 0, delta) >= level:
            continue
        lo, hi = 0.0, 50.0
        for _ in range(50):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if p_value(m, r, v, mid, delta) < level else (lo, mid)
        if lo > best["eps"]:
            best = dict(eps=lo, guesses=r, correct=v)
    return best


class Canary(nn.Module):
    """Wraps your model. Real rows pass through untouched; canary number i only pushes on weight i."""
    def __init__(self, model, canaries):
        super().__init__()
        self.model, self.canary = model, nn.Linear(canaries, 1, bias=False)
        nn.init.zeros_(self.canary.weight)

    def forward(self, x, tag):
        """tag: canary number of each row, or -1 for a real row."""
        z = torch.zeros(len(tag), self.canary.in_features)
        hit = tag >= 0
        z[hit, tag[hit]] = 1.0
        return self.model(x), self.canary(z).squeeze(-1)


def canary_loss(per_row_loss, canary_out, tag):
    """Your loss on real rows. On canary rows, a push so large it is clipped to exactly the clip norm."""
    return torch.where(tag >= 0, -1e4 * canary_out, per_row_loss).mean()


class Auditor:
    def __init__(self, canaries=1000, visits=1, seed=0, weight=1.0):
        """visits: how many rows each made-up person has. weight: how far each of those rows may push."""
        self.m, self.visits, self.weight = canaries, visits, weight
        self.included = np.random.default_rng(seed).random(canaries) < .5
        self.seen, self.sizes = [], []

    def tags(self):
        """Canary numbers to append to the training data, one per row."""
        return np.repeat(np.nonzero(self.included)[0], self.visits)

    def watch(self, wrapped, clip, expected_batch, batch):
        """Call after every optimizer step. Reads the released (noisy) gradient of the canary weights."""
        g = wrapped.canary.weight.grad.detach().reshape(-1).numpy()
        self.seen.append(-g * expected_batch / clip)
        self.sizes.append(batch)

    # Every choice below uses only what training released, never the coin flips, so the bound stays valid.
    def scores(self, sigma, rate):
        """How strongly each canary looks included. Uses noise cancelling if any noise was reused."""
        x = np.stack(self.seen).astype(float)
        twin = self._twins(x)
        if twin is not None:
            return np.max([np.abs(x[a] - x[b]) for a, b in twin], axis=0)
        j = np.arange(min(self.visits, 8) + 1.)[:, None, None]      # log-likelihood ratio, "in" against "out"
        push = j * self.weight
        t = binom.logpmf(j, self.visits, rate) + (push * x - push * push / 2) / sigma ** 2
        top = t.max(axis=0)
        return (top + np.log(np.exp(t - top).sum(axis=0))).sum(axis=0)

    @staticmethod
    def _twins(x):
        """Pairs of steps whose noise is nearly identical."""
        z = (x - x.mean(1, keepdims=True)) / np.maximum(x.std(1, keepdims=True), 1e-12)
        a, b = np.nonzero(np.triu(z @ z.T / x.shape[1], 1) > .5)
        return list(zip(a, b)) if len(a) else None

    def fixed_batches(self):
        """Random (Poisson) sampling gives batches of varying size. Constant size means shuffling."""
        s = np.array(self.sizes, float)
        s = s[s > .9 * np.median(s)]            # ignore a short last batch
        return bool(len(s) > 10 and s.std() < .25 * np.sqrt(s.mean()))

    def repeated_noise(self):
        return self._twins(np.stack(self.seen).astype(float)) is not None

    # ---- facts measured from the run itself -------------------------------------------------------
    def measured_noise(self):
        """Noise standard deviation in units of the clip norm, from the spread of the canary weights."""
        x = np.stack(self.seen)
        return float(np.median(np.abs(x - np.median(x))) / .6744898)

    def measured_rate(self, rows):
        return float(np.mean(self.sizes) / rows)

