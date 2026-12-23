"""python -m unittest discover -s tests   (no download)"""
import json
import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

from leakcheck import Auditor, Canary, canary_loss, epsilon_lower_bound
from leakcheck.audit import p_value

ROOT = Path(__file__).resolve().parent.parent


def play(visits=1, sigma=1.079, seed=0, repeat=False, fixed=False, steps=255, rate=1 / 51):
    """Feed the auditor the exact mechanism, without a neural network."""
    r, a = np.random.default_rng(seed), Auditor(1000, visits, seed)
    noise = sigma * r.normal(size=(51, 1000))
    for t in range(steps):
        z = noise[t % 51] if repeat else sigma * r.normal(size=1000)
        a.seen.append(a.included * r.binomial(visits, rate, 1000) + z)
        a.sizes.append(1600 if fixed else r.binomial(80000, .02))
    return a, epsilon_lower_bound(a.scores(a.measured_noise(), rate), a.included, 1e-5)["eps"]


class Statistics(unittest.TestCase):
    def test_same_p_values_as_the_browser(self):
        want = [0.003295280776279, 0.001582599905923, 0.005799968426044, 0.030209552232680]
        for (r, v, e), w in zip([(200, 146, .5), (1000, 990, 3), (20, 20, 0), (500, 498, 4.2)], want):
            self.assertAlmostEqual(p_value(4000, r, v, e, 1e-5), w, places=12)

    def test_coin_flip_scores_prove_nothing(self):
        r = np.random.default_rng(0)
        bounds = [epsilon_lower_bound(r.normal(size=1000), r.random(1000) < .5, 1e-5)["eps"] for _ in range(60)]
        self.assertLessEqual(sum(b > 0 for b in bounds), 6)        # 95% confidence: about 3 expected at most

    def test_never_beats_the_truth_on_a_known_mechanism(self):
        # Correct training at true eps 1.70: a sound audit must stay below it.
        self.assertLess(max(play(seed=s)[1] for s in range(15)), 1.703)


class Attack(unittest.TestCase):
    def test_many_visits_break_the_promise(self):
        self.assertGreater(play(visits=10)[1], 3.5)

    def test_reused_noise_is_found_and_cancelled(self):
        a, eps = play(repeat=True)
        self.assertTrue(a.repeated_noise())
        self.assertGreater(eps, 3)
        self.assertFalse(play()[0].repeated_noise())

    def test_measured_facts(self):
        a, _ = play(sigma=.5)
        self.assertAlmostEqual(a.measured_noise(), .5, delta=.02)
        self.assertAlmostEqual(a.measured_rate(80000), .02, delta=.001)
        self.assertFalse(a.fixed_batches())
        self.assertTrue(play(fixed=True)[0].fixed_batches())


class Wrapper(unittest.TestCase):
    def test_real_rows_are_untouched_and_canaries_push_one_weight(self):
        base = torch.nn.Linear(3, 1)
        m, x = Canary(base, 5), torch.randn(4, 3)
        tag = torch.tensor([-1, 2, -1, 4])
        out, c = m(x, tag)
        torch.testing.assert_close(out, base(x))
        canary_loss(out.squeeze(-1) ** 2, c, tag).backward()
        self.assertEqual(torch.nonzero(m.canary.weight.grad[0]).flatten().tolist(), [2, 4])


class EndToEnd(unittest.TestCase):
    def test_example_holds_breaks_and_flags(self):
        script = str(ROOT / "examples/check_my_training.py")
        jobs = [subprocess.Popen([sys.executable, script, *a], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                for a in ([], ["--rows", "10"], ["--noise", "0.4"])]       # side by side
        done = [j.communicate() for j in jobs]
        for j, (_, err) in zip(jobs, done):
            self.assertEqual(j.returncode, 0, err[-2000:])
        good, many, low = (out for out, _ in done)
        self.assertIn("not disproved", good)
        self.assertIn("PROMISE BROKEN", many)
        self.assertIn("PROMISE BROKEN", low)
        self.assertIn("TOO LOW", low)

    def test_published_results_agree_with_themselves(self):
        runs = json.loads((ROOT / "docs/results/hospital.json").read_text())["runs"]
        for k, r in runs.items():
            if "refused" not in r:
                self.assertEqual(r["disproved"], r["proven"] > r["claimed"])
                if r["true"]:
                    self.assertLess(r["proven"], r["true"], k)


if __name__ == "__main__":
    unittest.main()
