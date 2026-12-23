"""Patient-level privacy for DP-SGD when one person owns several rows.

Each row joins a batch independently with probability q, its gradient is clipped to norm w (times the clip norm),
and Gaussian noise of standard deviation sigma (times the clip norm) is added. A person with v rows then shifts
the output by at most w * Binomial(v, q). `epsilon` gives the resulting exact privacy after `steps` steps, and
`row_weight` finds the largest w that keeps a person with v rows inside a budget.
"""
from functools import lru_cache

import numpy as np
from scipy.special import ndtr
from scipy.stats import binom


def _step(sigma, q, v, w, grid):
    """Privacy loss of one step, discretised so that it never understates the loss (connect-the-dots,
    Doroshenko et al. 2022). Returns the lowest grid index and the masses, for adding and for removing the person."""
    k = np.arange(v + 1)
    logp = binom.logpmf(k, v, q)
    keep = logp > -60                       # dropped shifts have total chance below 1e-24
    k, logp = k[keep], logp[keep]
    s = w * k / sigma                       # shifts in units of the noise
    c = logp - s * s / 2

    def loss(x, slope=False):
        a = np.outer(x, s) + c
        top = a.max(1)
        e = np.exp(a - top[:, None])
        total = e.sum(1)
        return (top + np.log(total), e @ s / total) if slope else top + np.log(total)

    lo, hi = -13.0, 13.0 + s[-1]
    first, last = int(np.floor(loss(np.array([lo]))[0] / grid)), int(np.ceil(loss(np.array([hi]))[0] / grid))
    edge = np.arange(first, last + 1) * grid
    coarse = np.linspace(lo - .1, hi + .1, 3000)
    j = np.clip(np.searchsorted(loss(coarse), edge), 1, len(coarse) - 1)
    a, b = coarse[j - 1], coarse[j]
    x = a + (b - a) * .5
    for _ in range(5):                      # loss increases with x, so solve loss(x) = edge by Newton, kept in bracket
        f, d = loss(x, True)
        a, b = np.where(f < edge, x, a), np.where(f < edge, b, x)
        x = x - (f - edge) / np.maximum(d, 1e-300)
        x = np.where((x < a) | (x > b), (a + b) / 2, x)
    x[0], x[-1] = -np.inf, np.inf
    tail = lambda t: ndtr(-t)
    q_mass = -np.diff(tail(x))
    p_mass = -np.diff(np.exp(logp) @ tail(np.subtract.outer(x, s)).T)
    out = []
    for up, down, base in ((p_mass, q_mass, first), (q_mass[::-1], p_mass[::-1], -last)):
        e0 = np.arange(base, base + len(up)) * grid          # interval i runs from e0[i] to e0[i] + grid
        with np.errstate(over="ignore", invalid="ignore"):
            share = np.where(down > 0, down * np.exp(e0), 0)
        right = np.clip((up - share) / -np.expm1(-grid), 0, up)
        pmf = np.zeros(len(up) + 1)
        pmf[:-1] += up - right
        pmf[1:] += right
        out.append((base, pmf))
    return out


def _compose(base, pmf, steps, grid):
    """delta(eps) after `steps` independent steps. FFT over a window wide enough that wrap-around is negligible."""
    at = (base + np.arange(len(pmf))) * grid
    mean, sd = pmf @ at, np.sqrt(max(pmf @ at ** 2 - (pmf @ at) ** 2, 1e-18))
    half = 14 * sd * np.sqrt(steps) + 4 * np.abs(at).max() + 2
    n = 1 << int(np.ceil(np.log2(2 * half / grid)))
    centre = int(round(steps * mean / grid))
    a = np.zeros(n)
    np.add.at(a, (base + np.arange(len(pmf))) % n, pmf)
    total = np.maximum(np.fft.irfft(np.fft.rfft(a) ** steps, n), 0)
    idx = np.arange(centre - n // 2, centre + n // 2)
    mass, value = total[idx % n], idx * grid
    return lambda e: float(np.sum(mass * -np.expm1(np.minimum(e - value, 0))))


def epsilon(sigma, q, steps, v=1, w=1.0, delta=1e-5, grid=4e-3):
    """Privacy of a person with v rows, each clipped to w."""
    worst = 0.0
    for base, pmf in _step(sigma, q, v, w, grid):
        d = _compose(base, pmf, steps, grid)
        lo, hi = 0.0, 1000.0
        if d(0) <= delta:
            continue
        for _ in range(40):
            m = (lo + hi) / 2
            lo, hi = (m, hi) if d(m) > delta else (lo, m)
        worst = max(worst, hi)
    return worst


def _solve(f, target, lo, hi, tol=1e-4):
    """Largest x with increasing f(x) <= target, to relative accuracy tol. The returned x always satisfies it."""
    while (flo := f(lo)) > target:
        lo, hi = lo / 2, lo
    while (fhi := f(hi)) <= target:
        lo, hi, flo = hi, hi * 2, fhi
    turn = 0
    while hi - lo > tol * hi:
        t = np.log(target / flo) / np.log(fhi / flo) if flo > 0 and turn % 3 < 2 else .5
        t = min(max(t + (tol if turn % 2 else -tol), .02), .98)       # step to either side so both ends close in
        m = lo * (hi / lo) ** t
        fm = f(m)
        lo, flo, hi, fhi = (m, fm, hi, fhi) if fm <= target else (lo, flo, m, fm)
        turn += 1
    return lo


@lru_cache(None)
def push(target, q, steps, v=1, delta=1e-5):
    """Largest clip weight divided by noise that keeps a person with v rows inside the target. Only this ratio matters."""
    one = 1.0 if v == 1 else push(target, q, steps, 1, delta) / v
    return _solve(lambda r: epsilon(1.0, q, steps, v, r, delta), target, one, 1.5 * one)


def noise_for(target, q, steps, v=1, delta=1e-5):
    """Smallest noise that gives a person with v full-weight rows the target epsilon."""
    return 1 / push(target, q, steps, v, delta)


def row_weight(v, sigma, q, steps, target, delta=1e-5):
    """Largest clip weight, at most 1, that keeps a person with v rows inside the target."""
    return min(1.0, sigma * push(target, q, steps, v, delta))


def split_into_blocks(patient_ids, size, rng):
    """Splits each patient's rows at random into ceil(rows / size) nearly equal blocks.
    Returns the block number of every row and, for every block, how many blocks its patient has."""
    ids = np.unique(np.asarray(patient_ids), return_inverse=True)[1]
    order = rng.permutation(len(ids))
    order = order[np.argsort(ids[order], kind="stable")]
    _, first, count = np.unique(ids[order], return_index=True, return_counts=True)
    parts = -(-count // size)
    place = (np.arange(len(ids)) - np.repeat(first, count)) % np.repeat(parts, count)
    block = np.empty(len(ids), int)
    block[order] = np.repeat(np.cumsum(parts) - parts, count) + place
    return block, np.repeat(parts, parts)


class PatientBudget:
    """Gives every patient, not just every row, (eps, delta)-privacy, and keeps all their rows.

    Each patient's rows are split into blocks. Blocks join a batch independently, a block's gradients are averaged and
    clipped together, and its weight is the largest that keeps the whole patient inside the budget.

        budget = PatientBudget(patient_ids, eps=2, rate=1/51, steps=255, block=25)
        model  = GradSampleModule(model)                                               # both from Opacus
        opt    = DPOptimizer(opt, noise_multiplier=budget.sigma, max_grad_norm=clip,
                             expected_batch_size=budget.expected)
        for rows in budget.batches(seed):
            loss = per_row_loss(model(x[rows]), y[rows]).mean()
            loss.backward(); budget.pool(model, rows, clip); opt.step(); opt.zero_grad()

    A patient's blocks and weights depend only on that patient's own rows and on public settings.
    """
    def __init__(self, patient_ids, eps, rate, steps, delta=1e-5, block=25, seed=0):
        self.block, parts = split_into_blocks(patient_ids, block, np.random.default_rng(seed))
        self.sigma, self.rate, self.steps = noise_for(eps, rate, steps, 1, delta), rate, steps
        weight = {m: row_weight(int(m), self.sigma, rate, steps, eps, delta) for m in np.unique(parts)}
        self.weight = np.array([weight[m] for m in parts])
        self.expected = rate * self.weight.sum()

    def batches(self, seed=None):
        """Row numbers for each step. Every block joins independently with probability `rate`."""
        rng = np.random.default_rng(seed)
        for _ in range(self.steps):
            yield np.flatnonzero((rng.random(len(self.weight)) < self.rate)[self.block])

    def pool(self, model, rows, clip):
        """After backward(), before step(): replaces row gradients by clipped, weighted block gradients.
        The loss must be averaged over rows, which is what GradSampleModule expects by default."""
        import torch
        params = [p for p in model.parameters() if p.requires_grad]
        if len(rows) == 0:
            for p in params:
                p.grad_sample = torch.zeros(0, *p.shape, dtype=p.dtype, device=p.device)
            return
        block, index, count = np.unique(self.block[rows], return_inverse=True, return_counts=True)
        index = torch.as_tensor(index, device=params[0].device)
        for p in params:
            share = torch.as_tensor(1 / count, dtype=p.dtype, device=p.device).view(-1, *[1] * p.dim())
            p.grad_sample = share * torch.zeros(len(block), *p.shape, dtype=p.dtype, device=p.device).index_add_(0, index, p.grad_sample)
        norm = torch.sqrt(sum(p.grad_sample.flatten(1).pow(2).sum(1) for p in params))
        f = torch.as_tensor(self.weight[block], dtype=norm.dtype, device=norm.device) * torch.clamp(clip / (norm + 1e-6), max=1.0)
        for p in params:
            p.grad_sample.mul_(f.view(-1, *[1] * p.dim()))
