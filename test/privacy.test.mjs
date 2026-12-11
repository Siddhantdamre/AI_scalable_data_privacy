import test from 'node:test';
import assert from 'node:assert/strict';
import { epsilon, epsilonForEpochs, rdpStep, sigmaFor } from '../docs/lib/rdp.mjs';
import { binomCdf, cpUpper, epsLowerBound, audit, runScores } from '../docs/lib/audit.mjs';
import { makeData, train, accuracy } from '../docs/lib/dpsgd.mjs';

test('accountant matches Google dp_accounting on the repo\'s BMDP.py settings', () => {
  // Reference values from dp_accounting 0.7.0 RdpAccountant restricted to the same
  // integer orders (py/accountant_parity.py recomputes them in CI).
  const five = epsilonForEpochs({ n: 60000, batch: 256, sigma: 1.1, epochs: 5, delta: 1e-5 });
  assert.equal(five.steps, 1171);
  assert.ok(Math.abs(five.eps - 0.9160893360189479) < 1e-9);
  const sixty = epsilonForEpochs({ n: 60000, batch: 256, sigma: 1.1, epochs: 60, delta: 1e-5 });
  assert.ok(Math.abs(sixty.eps - 2.5969811785948673) < 1e-9);
});

test('full-batch RDP equals the Gaussian mechanism a/(2 sigma^2)', () => {
  assert.equal(rdpStep(1, 2, 5), 5 / 8);
  assert.equal(rdpStep(0, 2, 5), 0);
});

test('epsilon falls with more noise and rises with more steps', () => {
  const base = { q: 0.01, steps: 1000, delta: 1e-5 };
  assert.ok(epsilon({ ...base, sigma: 0.8 }).eps > epsilon({ ...base, sigma: 1.2 }).eps);
  assert.ok(epsilon({ ...base, sigma: 1, steps: 2000 }).eps > epsilon({ ...base, sigma: 1 }).eps);
});

test('sigmaFor inverts epsilon', () => {
  const s = sigmaFor({ q: 0.5, steps: 20, delta: 1e-5, targetEps: 2 });
  const e = epsilon({ q: 0.5, sigma: s, steps: 20, delta: 1e-5 }).eps;
  assert.ok(e <= 2 && e > 1.999);
});

test('Clopper-Pearson upper bound', () => {
  // 0 successes in n: closed form 1 - alpha^(1/n)
  assert.ok(Math.abs(cpUpper(0, 100, 0.025) - (1 - 0.025 ** (1 / 100))) < 1e-9);
  assert.ok(Math.abs(binomCdf(3, 10, 0.5) - 176 / 1024) < 1e-12);
  assert.equal(cpUpper(10, 10, 0.05), 1);
});

test('audit lower bound is 0 for a coin-flip attacker and grows with separation', () => {
  assert.equal(epsLowerBound({ fp: 50, nOut: 100, fn: 50, nIn: 100, delta: 1e-5 }).eps, 0);
  const perfect = epsLowerBound({ fp: 0, nOut: 250, fn: 0, nIn: 250, delta: 1e-5 }).eps;
  // ln(1 / (1 - 0.025^(1/250))) - a hard ceiling set by the number of runs
  assert.ok(perfect > 4.1 && perfect < 4.3);
});

test('units bug is identical to correct DP-SGD when C = 1, and not when C = 10', () => {
  const data = makeData({ n: 100, nTest: 10 });
  const cfg = { X: data.train.X, y: data.train.y, classes: 10, steps: 5, q: 0.5, sigma: 2, lr: 1, seed: 3 };
  const a = train({ ...cfg, clip: 1, variant: 'dpsgd' }), b = train({ ...cfg, clip: 1, variant: 'noise-no-C' });
  assert.deepEqual(a.W.map((r) => [...r]), b.W.map((r) => [...r]));
  const c = train({ ...cfg, clip: 10, variant: 'dpsgd' }), d = train({ ...cfg, clip: 10, variant: 'noise-no-C' });
  assert.notDeepEqual(c.W.map((r) => [...r]), d.W.map((r) => [...r]));
});

test('training learns (non-private) and the canary audit separates with no DP', () => {
  const data = makeData({ n: 300, nTest: 300, sep: 0.6 });
  const m = train({ X: data.train.X, y: data.train.y, classes: 10, steps: 20, q: 0.5, sigma: 0, clip: 10, lr: 2, variant: 'none' });
  assert.ok(accuracy(m, data.test) > 0.5);
  const sc = runScores({ data, cfg: { steps: 10, q: 0.5, sigma: 0, clip: 10, lr: 2, variant: 'none' }, R: 20 });
  const a = audit({ ...sc, delta: 1e-5 });
  assert.equal(a.fp + a.fn, 0);
});

test('correct DP-SGD never "fails" the audit at claimed eps=1 (small run)', () => {
  const data = makeData({ n: 300, nTest: 10, sep: 0.6 });
  const sigma = sigmaFor({ q: 0.5, steps: 10, delta: 1e-5, targetEps: 1 });
  const sc = runScores({ data, cfg: { steps: 10, q: 0.5, sigma, clip: 10, lr: 2, variant: 'dpsgd' }, R: 40 });
  assert.ok(audit({ ...sc, delta: 1e-5 }).epsLower <= 1);
});
