"""The patient-level accountant and trainer, checked against independent calculations. No download needed."""
import unittest

import numpy as np
import torch
from scipy.stats import binom, norm

from leakcheck.fast import patient_gradient, start, summed_gradient, train
from leakcheck.patient import PatientBudget, epsilon, noise_for, row_weight, split_into_blocks

Q, T = 1 / 51, 255


def autograd(p, x, y):
    """One flattened gradient per row, from PyTorch."""
    t = [torch.tensor(np.asarray(a), dtype=torch.float64, requires_grad=True) for a in p]
    rows = []
    for xi, yi in zip(torch.tensor(x, dtype=torch.float64), torch.tensor(y, dtype=torch.float64)):
        out = torch.tanh(xi @ t[0] + t[1]) @ t[2] + t[3]
        g = torch.autograd.grad(torch.nn.functional.binary_cross_entropy_with_logits(out, yi), t)
        rows.append(np.concatenate([a.numpy().ravel() for a in g]))
    return np.array(rows)


def flat(g):
    return np.concatenate([np.ravel(a) for a in g])


class Accountant(unittest.TestCase):
    def test_matches_google_dp_accounting(self):
        for v, google in ((1, 1.703), (2, 3.695), (4, 8.19), (10, 25.129)):       # docs/results/visits.json
            self.assertAlmostEqual(epsilon(1.079, Q, T, v), google, delta=.01)

    def test_matches_the_formula_when_nothing_is_random(self):
        s, e = 3.0, epsilon(3.0, 1.0, 1, 1, 1.0)      # q = 1: the plain Gaussian mechanism
        self.assertAlmostEqual(norm.cdf(.5 / s - e * s) - np.exp(e) * norm.cdf(-.5 / s - e * s), 1e-5, delta=2e-8)

    def test_monte_carlo_agrees(self):
        """Simulate one patient's whole training run and measure delta directly."""
        rng, s, w, v, q, t, e = np.random.default_rng(0), 1.0, .4, 5, .1, 20, 1.5
        z = rng.normal(size=(200000, t)) + w * rng.binomial(v, q, size=(200000, t)) / s
        k = np.arange(v + 1)
        loss = np.log((binom.pmf(k, v, q) * np.exp(z[..., None] * w * k / s - (w * k / s) ** 2 / 2)).sum(-1)).sum(1)
        x = np.maximum(-np.expm1(e - loss), 0)
        delta, sd = x.mean(), x.std() / np.sqrt(len(x))
        self.assertGreater(epsilon(s, q, t, v, w, delta - 5 * sd), e)
        self.assertLess(epsilon(s, q, t, v, w, delta + 5 * sd), e + .002)

    def test_every_patient_stays_inside_the_budget_and_uses_it(self):
        s = noise_for(2.0, Q, T)
        for v in (2, 7, 30):
            w = row_weight(v, s, Q, T, 2.0)
            e = epsilon(s, Q, T, v, w, grid=2e-3)
            self.assertLess(e, 2.002)
            self.assertGreater(e, 1.98)
            self.assertGreater(v * w, 1.2)            # the spreading bonus


class Trainer(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(1)
        self.x, self.y = rng.normal(size=(12, 5)).astype(np.float32), (rng.random(12) < .5).astype(np.float32)
        self.owner = np.array([0, 0, 0, 1, 2, 2, 3, 3, 3, 3, 3, 4])
        self.p, self.w = start(5, rng), rng.random(12).astype(np.float32)
        self.g = autograd(self.p, self.x, self.y)

    def test_row_clipping_matches_autograd(self):
        for clip in (.05, .4, 100):
            want = (self.g * (self.w * np.minimum(1, clip / np.linalg.norm(self.g, axis=1)))[:, None]).sum(0)
            np.testing.assert_allclose(flat(summed_gradient(self.p, self.x, self.y, self.w, clip)), want, atol=1e-5)

    def test_patient_clipping_matches_autograd(self):
        for clip in (.05, .4, 100):
            means = np.array([self.g[self.owner == j].mean(0) for j in range(5)])
            share = np.array([1, .2, .5, .7, .1])
            want = (means * (share * np.minimum(1, clip / np.linalg.norm(means, axis=1)))[:, None]).sum(0)
            got = patient_gradient(self.p, self.x, self.y, self.owner, clip, share)
            np.testing.assert_allclose(flat(got), want, atol=1e-5)

    def test_picking_rows_uses_at_most_that_many_and_every_patient_equally(self):
        """With no clipping and no noise, one step moves by the average of `pick` rows of each sampled patient."""
        import leakcheck.fast as fast
        seen, real = [], fast.patient_gradient
        fast.patient_gradient = lambda p, x, y, owner, *a: seen.append(np.bincount(owner, minlength=5)) or real(p, x, y, owner, *a)
        try:
            train(self.x, self.y, 0, .5, 400, .1, owner=self.owner, pick=2)
        finally:
            fast.patient_gradient = real
        seen = np.array(seen)
        self.assertEqual(seen.max(0).tolist(), [2, 1, 2, 2, 1])
        self.assertTrue((np.abs((seen > 0).mean(0) - .5) < .1).all())


class Blocks(unittest.TestCase):
    who = np.repeat([7, 3, 9, 20], [10, 1, 4, 7])

    def test_every_row_lands_in_one_block_of_its_own_patient(self):
        block, parts = split_into_blocks(self.who, 3, np.random.default_rng(0))
        for b in range(len(parts)):
            self.assertEqual(len(set(self.who[block == b])), 1)
            self.assertIn((block == b).sum(), (1, 2, 3))
        self.assertEqual({w: len(set(block[self.who == w])) for w in self.who}, {7: 4, 3: 1, 9: 2, 20: 3})

    def test_opacus_step_matches_autograd_and_never_exceeds_the_weights(self):
        from opacus.grad_sample import GradSampleModule
        rng = np.random.default_rng(3)
        x, y = rng.normal(size=(22, 5)), (rng.random(22) < .5).astype(float)
        p = start(5, rng)
        net = torch.nn.Sequential(torch.nn.Linear(5, 32), torch.nn.Tanh(), torch.nn.Linear(32, 1)).double()
        with torch.no_grad():
            for t, a in zip(net.parameters(), (p[0].T, p[1], p[2][None], p[3][None])):
                t.copy_(torch.tensor(a))
        net = GradSampleModule(net)
        budget = PatientBudget(self.who, 2.0, Q, T, block=3)
        rows = np.array([0, 1, 2, 5, 9, 10, 12, 13, 17, 21])
        for clip in (.1, 1.0, 50.0):
            net.zero_grad()
            out = net(torch.tensor(x[rows])).squeeze(-1)
            torch.nn.functional.binary_cross_entropy_with_logits(out, torch.tensor(y[rows])).backward()
            budget.pool(net, rows, clip)
            got = torch.cat([t.grad_sample.flatten(1) for t in net.parameters()], 1).numpy()
            g, want = autograd(p, x[rows], y[rows]), []
            for b in np.unique(budget.block[rows]):
                m = g[budget.block[rows] == b].mean(0)
                want.append(budget.weight[b] * m * min(1, clip / np.linalg.norm(m)))
            np.testing.assert_allclose(np.linalg.norm(got, axis=1), np.linalg.norm(want, axis=1), rtol=1e-4)
            self.assertTrue((np.linalg.norm(got, axis=1) <= clip * budget.weight[np.unique(budget.block[rows])] + 1e-9).all())

    def test_spreading_never_raises_renyi_divergence(self):
        """The theorem in the paper: at a fixed total push, more independent blocks leak no more (integer orders)."""
        for a, q, total in ((2, .02, 1.0), (4, .1, 2.0), (6, .3, .7)):
            values = []
            for v in (1, 2, 3, 5):
                k = np.stack(np.meshgrid(*[np.arange(v + 1)] * a, indexing="ij"), -1).reshape(-1, a)
                s = total * k / v
                pairs = (s.sum(1) ** 2 - (s ** 2).sum(1)) / 2
                values.append((binom.pmf(k, v, q).prod(1) * np.exp(pairs)).sum())
            self.assertTrue((np.diff(values) <= 1e-12).all(), values)


if __name__ == "__main__":
    unittest.main()
