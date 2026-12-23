"""Exact privacy of each run in leakcheck/runs.py, from Google's dp_accounting (random sampling only).
pip install dp-accounting==0.7.0 ; python py/true_epsilon.py > docs/results/true_epsilon.json"""
import json

import numpy as np
from dp_accounting.pld import privacy_loss_distribution as pld
from scipy.stats import binom

Q, T, SIGMA, DELTA = 1 / 51, 255, 1.079, 1e-5


def eps(sigma, q=Q, visits=1, grid=None):
    grid = grid or (1e-3 if visits <= 4 else 1e-2)       # finer grids give the same three digits
    if visits == 1:
        d = pld.from_gaussian_mechanism(sigma, sampling_prob=q, use_connect_dots=True, value_discretization_interval=grid)
    else:
        k = np.arange(visits + 1)
        d = pld.from_mixture_gaussian_mechanism(sigma, k.tolist(), binom.pmf(k, visits, q).tolist(), use_connect_dots=True, value_discretization_interval=grid)
    return round(float(d.self_compose(T).get_epsilon_for_delta(DELTA)), 3)


JOBS = dict(correct=(SIGMA, 1), one_visit=(SIGMA, 1), visits2=(SIGMA, 2), visits4=(SIGMA, 4), visits10=(SIGMA, 10),
            visits40=(SIGMA, 40), noise_units=(SIGMA / 4, 1), workers=(SIGMA / 2, 1))


def run(j):
    return eps(j[0], visits=j[1])


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(2) as ex:
        print(json.dumps(dict(zip(JOBS, ex.map(run, JOBS.values()))), indent=1))
