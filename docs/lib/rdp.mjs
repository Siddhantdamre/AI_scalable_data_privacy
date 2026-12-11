// Renyi-DP accountant for DP-SGD: the Poisson-subsampled Gaussian mechanism.
//
// For an integer order a, the RDP of one step with sampling rate q and noise
// multiplier sigma is log(A_a) / (a - 1), where (Mironov, Talwar, Zhang 2019)
//   A_a = sum_{k=0..a} C(a,k) (1-q)^(a-k) q^k exp((k^2 - k) / (2 sigma^2)).
// RDP composes additively over steps. Conversion to (eps, delta) uses the
// tighter bound that Google's dp_accounting library also uses:
//   eps = rdp + log1p(-1/a) - (log(delta) + log(a)) / (a - 1).
//
// Only integer orders are used. dp_accounting also tries fractional orders, so
// its epsilon can be slightly smaller; restricted to the same integer orders the
// two agree to ~1e-9 (py/accountant_parity.py checks this in CI). Using fewer
// orders can only make our epsilon larger, never smaller, so it stays a valid
// (conservative) guarantee.

export const ORDERS = [...Array.from({ length: 63 }, (_, i) => i + 2), 128, 256, 512];

function logAdd(x, y) {
  if (x === -Infinity) return y;
  if (y === -Infinity) return x;
  const m = Math.max(x, y);
  return m + Math.log1p(Math.exp(-Math.abs(x - y)));
}

function logBinom(n, k) {
  let s = 0;
  for (let i = 1; i <= k; i++) s += Math.log(n - k + i) - Math.log(i);
  return s;
}

/** RDP of one subsampled-Gaussian step at integer order a. */
export function rdpStep(q, sigma, a) {
  if (!Number.isInteger(a) || a < 2) throw new Error('integer order >= 2 required');
  if (q === 0) return 0;
  if (sigma === 0) return Infinity;
  if (q === 1) return a / (2 * sigma * sigma);
  let logA = -Infinity;
  for (let k = 0; k <= a; k++) {
    const term = logBinom(a, k) + k * Math.log(q) + (a - k) * Math.log1p(-q) + (k * k - k) / (2 * sigma * sigma);
    logA = logAdd(logA, term);
  }
  return logA / (a - 1);
}

/** (eps, best order) for `steps` DP-SGD steps at sampling rate q, noise sigma. */
export function epsilon({ q, sigma, steps, delta, orders = ORDERS }) {
  if (!(delta > 0 && delta < 1)) throw new Error('delta must be in (0,1)');
  let best = { eps: Infinity, order: null };
  for (const a of orders) {
    const rdp = steps * rdpStep(q, sigma, a);
    const eps = rdp + Math.log1p(-1 / a) - (Math.log(delta) + Math.log(a)) / (a - 1);
    if (eps < best.eps) best = { eps: Math.max(0, eps), order: a };
  }
  return best;
}

/** Smallest noise multiplier reaching eps <= target (bisection; eps falls as sigma rises). */
export function sigmaFor({ q, steps, delta, targetEps }) {
  let lo = 0.1, hi = 100;
  if (epsilon({ q, sigma: hi, steps, delta }).eps > targetEps) throw new Error('target eps unreachable');
  for (let i = 0; i < 60; i++) {
    const mid = (lo + hi) / 2;
    if (epsilon({ q, sigma: mid, steps, delta }).eps > targetEps) lo = mid; else hi = mid;
  }
  return hi;
}

/** Epsilon of a "train for E epochs with batch B on n examples" config, as tf-privacy reports it. */
export function epsilonForEpochs({ n, batch, sigma, epochs, delta }) {
  const q = batch / n;
  const steps = Math.floor(epochs * n / batch);
  return { q, steps, ...epsilon({ q, sigma, steps, delta }) };
}
