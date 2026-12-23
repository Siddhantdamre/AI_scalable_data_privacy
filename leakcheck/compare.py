"""Six ways to promise every PATIENT the same epsilon, on real data, with equal tuning effort.

python -m leakcheck.compare tune  hospital     picks settings on validation patients (seeds 100+)
python -m leakcheck.compare final hospital     scores them once on test patients (new seeds)

cap       keep at most k rows per patient, extra noise so that k rows stay inside the budget
whole     sample whole patients, average each one's gradients, weight min(k, rows) / k  (user-level DP-SGD)
even      keep every row, clip each to min(k, rows) / rows                 (weights of Epasto et al. 2020)
taper     keep every row, clip each to the exact largest weight the budget allows
blocks    split each patient's rows into blocks of about k, average and clip inside a block, sample blocks
          separately, and give each block the largest weight the budget allows (this project).
          k = 1 is taper, k = everything is whole
flat      blocks without the bonus: weight 1 / (number of blocks). Scored in the final run only, to see what the bonus adds
rows      ordinary DP-SGD: keeps the promise for rows only. Not a fair competitor, shown for scale
plain     no privacy
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from itertools import product
from pathlib import Path

import numpy as np

from . import hospital, sepsis
from .fast import predict, roc_auc, train
from .patient import push, split_into_blocks

OUT = Path(__file__).resolve().parent.parent / "docs" / "results"
RATE, STEPS, DELTA = 1 / 51, 255, 1e-5
EPS = (1, 2, 4, 8)
DATA = dict(hospital=(hospital.load, (2000, 8000, 57214), (1, 2, 3, 5, 10), (1, 2, 3, 5, 99)),
            sepsis=(sepsis.load, (500, 2000), (1, 5, 15, 40, 100), (2, 5, 12, 25, 999)))
LRS, CLIPS = (.25, .5, 1, 2, 4, 8), (.3, 1.0, 3.0)
METHODS = ("cap", "whole", "even", "taper", "blocks", "rows", "plain")
V = (1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 28, 40, 60, 100, 180, 336)
PUSH = {}
OFTEN = {}               # user-wise sampling: how often a patient is sampled, for each number of rows used
KEYS = ("size", "eps", "method", "k", "lr", "clip")
WORKERS = 6


@lru_cache(None)
def data(name):
    (x, y, who), test = DATA[name][0]()
    return (x, y, np.unique(who, return_inverse=True)[1]), test


def weights(counts, eps, k):
    """Row weight for each patient size. Between the sizes in V the total weight is rounded down, never up."""
    sigma = 1 / PUSH[eps, k]
    total = np.array([v * sigma * PUSH[eps, v] for v in V])
    at = np.searchsorted(V, counts, side="right") - 1
    assert counts.max() <= V[-1]
    return sigma, np.minimum(1, np.minimum.accumulate(total[::-1])[::-1][at] / counts)


def run(name, size, eps, method, k, lr, clip, seed, split):
    """Trains on `size` patients. split 'val' scores on other training patients, 'test' on the held-out ones."""
    (x, y, who), test = data(name)
    rng = np.random.default_rng([seed, size])
    everyone = who.max() + 1
    people = rng.permutation(everyone)

    def rows_of(some):
        chosen = np.zeros(everyone, bool)
        chosen[some] = True
        return np.flatnonzero(chosen[who])

    if split == "val":
        fifth = len(people) // 5
        hold = rows_of(people[:min(fifth, 4000 if name == "sepsis" else fifth)])
        xt, yt, wt = x[hold], y[hold], who[hold]
        people = people[fifth:]
    else:
        xt, yt, wt = test
    keep = rows_of(people[:size])
    x, y, who = x[keep], y[keep], who[keep]
    if method == "cap":
        o = rng.permutation(len(who))
        o = o[np.argsort(who[o], kind="stable")]
        first = np.r_[True, who[o][1:] != who[o][:-1]]
        rank = np.arange(len(o)) - np.maximum.accumulate(np.where(first, np.arange(len(o)), 0))
        o = o[rank < k]
        x, y, who = x[o], y[o], who[o]
    _, inv, count = np.unique(who, return_inverse=True, return_counts=True)
    kw = dict(sigma=0.0) if method == "plain" else dict(sigma=1 / PUSH[eps, 1])
    if method == "cap":
        kw["sigma"] = 1 / PUSH[eps, k]
    if method == "whole":
        kw["owner"], kw["weight"] = who, (np.minimum(k, count) / k)[inv]
    if method == "even":
        kw["sigma"], kw["weight"] = 1 / PUSH[eps, k], np.minimum(1, k / count)[inv]
    if method == "taper":
        kw["sigma"], w = weights(count, eps, k)
        kw["weight"] = w[inv]
    if method in ("blocks", "flat"):
        kw["owner"], parts = split_into_blocks(who, k, rng)
        parts = parts[kw["owner"]]
        kw["weight"] = weights(parts, eps, 1)[1] if method == "blocks" else 1 / parts
    rate = RATE
    if method == "userwise":
        rate = OFTEN[name, k]
        kw = dict(sigma=1 / PUSH[eps, 1, rate], owner=who, pick=k)
    with np.errstate(over="ignore", invalid="ignore"):
        p = predict(train(x, y, seed, rate, STEPS, lr, clip, **kw), xt)
    p = np.nan_to_num(p)
    once = np.random.default_rng(0).permutation(len(wt))
    once = once[np.unique(wt[once], return_index=True)[1]]
    return dict(auc=roc_auc(yt, p), auc_patient=roc_auc(yt[once], p[once]), rows=len(x))


def options(name, method):
    k = DATA[name][3] if method in ("blocks", "userwise") else DATA[name][2] if method in ("cap", "whole", "even", "taper") else (1,)
    return product(k, LRS, CLIPS)


def job(a):
    return a, run(*a)


def solve(a):
    return *a, push(a[0], RATE, STEPS, a[1], DELTA)


def accounting():
    """The table every run shares: largest clip weight / noise for each budget and number of rows."""
    f = OUT / "push.json"
    if not f.exists():
        with ProcessPoolExecutor(WORKERS) as pool:
            jobs = sorted(product(EPS, V), key=lambda a: -a[1])
            f.write_text(json.dumps(sorted(pool.map(solve, jobs))) + "\n", newline="\n")
    PUSH.update({(e, v): p for e, v, p in json.loads(f.read_text())})
    f = OUT / "userwise.json"
    if f.exists():
        for name, k, rate, e, p in json.loads(f.read_text()):
            OFTEN[name, k], PUSH[e, 1, rate] = rate, p


def score(pool, name, cells, seeds, split, got):
    """Adds results for every (size, eps, method, k, lr, clip) to `got`. Slowest first."""
    jobs = [(name, *c, s, split) for c in cells for s in seeds(c)]
    for a, r in pool.map(job, sorted(jobs, key=lambda j: (-j[1], j[3] != "whole")), chunksize=2):
        got.setdefault(a[1:7], []).append(r)


def tune(pool, name, cells):
    """Two rounds, the same for every method: all settings on one seed (two on the smallest set), then the best 12 on three more."""
    got, small = {}, min(DATA[name][1])
    mean = lambda c: np.mean([r["auc"] for r in got[c]])
    every = {c: [(*c, *o) for o in options(name, c[2])] for c in cells}
    score(pool, name, sum(every.values(), []), lambda c: range(100, 102 if c[0] == small else 101), "val", got)
    best = {c: sorted(o, key=mean)[-12:] for c, o in every.items()}
    score(pool, name, sum(best.values(), []), lambda c: range(102, 105), "val", got)
    return {max(o, key=mean): got[max(o, key=mean)] for o in best.values()}


def main(stage, name, seeds):
    accounting()
    load, sizes, *_ = DATA[name]
    load()
    cells = [(n, e, m) for n in sizes for m in METHODS for e in (EPS if m != "plain" else (0,))]
    f = OUT / f"tuned_{name}.json"
    with ProcessPoolExecutor(WORKERS, initializer=accounting) as pool:
        if stage == "tune":
            got = tune(pool, name, cells)
        else:
            chosen, got = [tuple(c[k] for k in KEYS) for c in json.loads(f.read_text())], {}
            chosen += [(*c[:2], "flat", *c[3:]) for c in chosen if c[2] == "blocks"]
            score(pool, name, chosen, lambda c: range(seeds), "test", got)
            f = OUT / f"compare_{name}.json"
    rows = [dict(zip(KEYS, c), auc=[round(r["auc"], 5) for r in rs], auc_patient=[round(r["auc_patient"], 5) for r in rs],
                 rows=rs[0]["rows"]) for c, rs in sorted(got.items())]
    f.write_text(json.dumps(rows, indent=0) + "\n", newline="\n")
    for n, e in dict.fromkeys(c[:2] for c in cells):
        print(n, e, "  ".join(f"{r['method']} {np.mean(r['auc']):.4f} (k{r['k']} lr{r['lr']} c{r['clip']})"
                              for r in rows if (r["size"], r["eps"]) == (n, e)), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 20)
