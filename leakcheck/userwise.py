"""The strongest published rival, added after the predictions were written: user-wise DP-SGD
(Chua et al. 2024; Charles et al. 2024). Sample patients, average k of each one's rows, clip the average.

Using fewer rows per patient leaves room to sample patients more often at the same computing cost, so the
sampling rate is raised until the expected number of rows per step equals every other method's.

python -m leakcheck.userwise hospital     tunes on validation patients, then scores once on test patients
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from . import compare as c
from .patient import push


def solve(a):
    name, k, rate, eps = a
    return name, k, rate, eps, push(eps, rate, c.STEPS, 1, c.DELTA)


def main(name):
    f = c.OUT / "userwise.json"
    if not f.exists():
        jobs = []
        for n in c.DATA:
            v = np.bincount(c.data(n)[0][2])
            jobs += [(n, k, float(c.RATE * v.sum() / np.minimum(v, k).sum()), e) for k in c.DATA[n][3] for e in c.EPS]
        with ProcessPoolExecutor(4) as pool:
            f.write_text(json.dumps(list(pool.map(solve, jobs)), indent=0) + "\n", newline="\n")
    cells = [(n, e, "userwise") for n in c.DATA[name][1] for e in c.EPS]
    with ProcessPoolExecutor(c.WORKERS, initializer=c.accounting) as pool:
        best, got = c.tune(pool, name, cells), {}
        c.score(pool, name, list(best), lambda _: range(20), "test", got)
    for path, d in ((f"tuned_userwise_{name}.json", best), (f"compare_userwise_{name}.json", got)):
        rows = [dict(zip(c.KEYS, k), **{m: [round(r[m], 5) for r in rs] for m in ("auc", "auc_patient")}, rows=rs[0]["rows"])
                for k, rs in sorted(d.items())]
        (c.OUT / path).write_text(json.dumps(rows, indent=0) + "\n", newline="\n")
        for r in rows:
            print(path, [r[k] for k in c.KEYS], round(float(np.mean(r["auc"])), 4), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
