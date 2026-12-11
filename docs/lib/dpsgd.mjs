// DP-SGD for multinomial logistic regression, written out by hand so every step
// that matters for the privacy proof is visible: Poisson sampling, per-example
// clipping, Gaussian noise scaled to the clip norm.
//
// `variant` selects one of these implementations:
//   'dpsgd'      correct DP-SGD (Abadi et al. 2016).
//   'noise-no-C' clips per example to C but draws noise with std sigma instead of
//                sigma * C (a units bug that only shows up when C != 1).
//   'none'       plain SGD, no clipping or noise (sanity check for the audit).

import { rng } from './rng.mjs';

export function makeData({ n = 1000, nTest = 1000, d = 20, classes = 10, sep = 1.2, seed = 1 } = {}) {
  const r = rng(seed);
  const means = Array.from({ length: classes }, () => Array.from({ length: d }, () => sep * r.normal()));
  const draw = (m) => {
    const X = [], y = [];
    for (let i = 0; i < m; i++) {
      const c = Math.floor(r.uniform() * classes);
      X.push(means[c].map((v) => v + r.normal()));
      y.push(c);
    }
    return { X, y };
  };
  return { train: draw(n), test: draw(nTest), d, classes };
}

function logits(W, b, x) {
  const K = W.length, z = new Float64Array(K);
  for (let k = 0; k < K; k++) {
    let s = b[k];
    const w = W[k];
    for (let j = 0; j < x.length; j++) s += w[j] * x[j];
    z[k] = s;
  }
  return z;
}

function softmax(z) {
  let m = -Infinity;
  for (const v of z) if (v > m) m = v;
  let s = 0;
  const p = new Float64Array(z.length);
  for (let k = 0; k < z.length; k++) { p[k] = Math.exp(z[k] - m); s += p[k]; }
  for (let k = 0; k < z.length; k++) p[k] /= s;
  return p;
}

/**
 * Train. X rows may be longer than d (the audit appends a canary feature).
 * Returns { W, b } where W is K x D and b is K.
 */
export function train({ X, y, classes, steps, q, sigma, clip, lr, variant = 'dpsgd', seed = 0 }) {
  const r = rng(seed);
  const n = X.length, D = X[0].length, K = classes;
  const W = Array.from({ length: K }, () => new Float64Array(D));
  const b = new Float64Array(K);
  const expected = q * n; // DP-SGD divides by the expected batch size, not the realised one
  const gW = Array.from({ length: K }, () => new Float64Array(D));
  const gb = new Float64Array(K);
  const eW = Array.from({ length: K }, () => new Float64Array(D));
  const eb = new Float64Array(K);

  for (let t = 0; t < steps; t++) {
    for (let k = 0; k < K; k++) { gW[k].fill(0); }
    gb.fill(0);
    for (let i = 0; i < n; i++) {
      if (r.uniform() >= q) continue; // Poisson sampling: each example independently
      const x = X[i];
      const p = softmax(logits(W, b, x));
      p[y[i]] -= 1; // d loss / d logits
      // Per-example gradient norm^2 = |p|^2 (|x|^2 + 1) for this model.
      let pn = 0, xn = 1;
      for (let k = 0; k < K; k++) pn += p[k] * p[k];
      for (let j = 0; j < D; j++) xn += x[j] * x[j];
      const norm = Math.sqrt(pn * xn);
      const scale = variant === 'none' ? 1 : Math.min(1, clip / (norm + 1e-12));
      for (let k = 0; k < K; k++) {
        const c = p[k] * scale;
        if (c === 0) continue;
        const g = gW[k];
        for (let j = 0; j < D; j++) g[j] += c * x[j];
        gb[k] += c;
      }
    }
    const std = variant === 'none' ? 0 : variant === 'noise-no-C' ? sigma : sigma * clip;
    for (let k = 0; k < K; k++) {
      for (let j = 0; j < D; j++) eW[k][j] = std ? std * r.normal() : 0;
      eb[k] = std ? std * r.normal() : 0;
    }
    const denom = variant === 'none' ? Math.max(1, expected) : expected;
    for (let k = 0; k < K; k++) {
      const w = W[k], g = gW[k], e = eW[k];
      for (let j = 0; j < D; j++) w[j] -= lr * (g[j] + e[j]) / denom;
      b[k] -= lr * (gb[k] + eb[k]) / denom;
    }
  }
  return { W, b };
}

export function accuracy({ W, b }, { X, y }) {
  let ok = 0;
  for (let i = 0; i < X.length; i++) {
    const z = logits(W, b, X[i]);
    let best = 0;
    for (let k = 1; k < z.length; k++) if (z[k] > z[best]) best = k;
    if (best === y[i]) ok++;
  }
  return ok / X.length;
}
