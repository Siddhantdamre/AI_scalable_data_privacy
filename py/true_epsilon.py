"""Exact privacy of each run in leakcheck/runs.py, from Google's dp_accounting (random sampling only).
pip install dp-accounting==0.7.0 ; python py/true_epsilon.py > docs/results/true_epsilon.json"""
import json

import numpy as np
from dp_accounting.pld import privacy_loss_distribution as pld
from scipy.stats import binom

Q, T, SIGMA, SIGMA_ACC, DELTA = 1 / 51, 255, 1.079, None, 1e-5


def eps(sigma, q=Q, visits=1):
    if visits == 1:
        d = pld.from_gaussian_mechanism(sigma, sampling_prob=q, use_connect_dots=True)
    else:
        k = np.arange(visits + 1)
        d = pld.from_mixture_gaussian_mechanism(sigma, k.tolist(), binom.pmf(k, visits, q).tolist(), use_connect_dots=True)
    return round(float(d.self_compose(T).get_epsilon_for_delta(DELTA)), 3)


out = dict(correct=eps(SIGMA), one_visit=eps(SIGMA), visits2=eps(SIGMA, visits=2), visits4=eps(SIGMA, visits=4),
           visits10=eps(SIGMA, visits=10), visits40=eps(SIGMA, visits=40), noise_units=eps(SIGMA / 4),
           workers=eps(SIGMA / 2))
if __name__ == "__main__":
    print(json.dumps(out, indent=1))
