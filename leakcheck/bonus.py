"""How much harder a patient with v rows may push, compared with sampling the whole patient at once.

python -m leakcheck.bonus    writes docs/results/bonus.json (about a minute)
"""
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.special import log_ndtr, ndtr

from .patient import epsilon, push

OUT = Path(__file__).resolve().parent.parent / "docs" / "results" / "bonus.json"
DELTA = 1e-5


def gaussian_push(eps, delta=DELTA):
    """Largest shift / noise of one plain Gaussian release that is (eps, delta)-private (Balle & Wang 2018)."""
    return brentq(lambda m: ndtr(m / 2 - eps / m) - np.exp(eps + log_ndtr(-m / 2 - eps / m)) - delta, 1e-3, 50)


def limit(eps, q, steps):
    """Bonus as v grows without bound: the random sampling averages out and a plain Gaussian release is left."""
    return gaussian_push(eps) / (q * np.sqrt(steps)) / push(eps, q, steps, 1, DELTA)


def bonus(a):
    eps, q, steps, v = a
    return dict(eps=eps, q=q, steps=steps, v=v, bonus=v * push(eps, q, steps, v, DELTA) / push(eps, q, steps, 1, DELTA),
                limit=limit(eps, q, steps))


def main():
    # Same number of passes over the data (5) at every batch size, so the same amount of computing.
    jobs = [(e, 1 / b, 5 * b, v) for e, b, v in product((1, 2, 4, 8), (4, 13, 51, 200), (2, 5, 10, 40))]
    with ProcessPoolExecutor(4) as pool:
        rows = list(pool.map(bonus, jobs))
    OUT.write_text(json.dumps(rows, indent=0) + "\n", newline="\n")
    for r in rows:
        if r["v"] in (2, 40):
            print({k: round(x, 4) for k, x in r.items()})


if __name__ == "__main__":
    main()
