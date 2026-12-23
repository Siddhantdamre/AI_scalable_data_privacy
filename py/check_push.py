"""Checks docs/results/push.json against Google's dp_accounting: no patient may exceed the budget.
pip install dp-accounting==0.7.0 ; python py/check_push.py"""
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from dp_accounting.pld import privacy_loss_distribution as pld
from scipy.stats import binom

OUT = Path(__file__).resolve().parent.parent / "docs" / "results"


def check(a):
    eps, v, push = a
    k = np.arange(v + 1)
    p = binom.pmf(k, v, 1 / 51)
    k, p = k[p > 1e-24], p[p > 1e-24]
    d = pld.from_mixture_gaussian_mechanism(1.0, (k * push).tolist(), (p / p.sum()).tolist(), use_connect_dots=True,
                                            value_discretization_interval=3e-3)
    return dict(budget=eps, rows=v, google=round(float(d.self_compose(255).get_epsilon_for_delta(1e-5)), 4))


if __name__ == "__main__":
    jobs = [a for a in json.loads((OUT / "push.json").read_text()) if a[1] in (1, 2, 4, 10, 40)]
    with ProcessPoolExecutor(4) as pool:
        rows = list(pool.map(check, jobs))
    (OUT / "push_check.json").write_text(json.dumps(rows, indent=0) + "\n", newline="\n")
    worst = max(r["google"] - r["budget"] for r in rows)
    print("largest excess over the budget", worst, "furthest below", min(r["google"] - r["budget"] for r in rows))
    assert worst < 5e-4
