// Empirical privacy audit (Jagielski, Ullman, Oprea 2020; Nasr et al. 2021).
//
// Train R models WITH a canary example and R WITHOUT it, using fresh randomness
// each time. An attacker sees only the final weights and guesses "canary was in".
// Any (eps, delta)-DP training forces, for every guessing rule,
//     FPR + e^eps * FNR >= 1 - delta   and   FNR + e^eps * FPR >= 1 - delta.
// So with high-confidence upper bounds on FPR and FNR (Clopper-Pearson),
//     eps >= log((1 - delta - FPR_hi) / FNR_hi)
// is a statistically valid LOWER bound on the true epsilon. If it exceeds the
// epsilon the accountant claims, the implementation is provably not as private
// as it says.
//
// Canary: a point whose only non-zero feature is one the real data never uses.
// Every weight on that feature is then moved only by the canary and by noise,
// which is the setting where audits of DP-SGD come close to the theory.
// The threshold is chosen on one half of the runs and the bound is computed on
// the other half, so the choice does not inflate the bound.

import { train } from './dpsgd.mjs';

// ---------- binomial tail and Clopper-Pearson ----------
function logGamma(x) {
  const c = [76.18009172947146, -86.50532032941677, 24.01409824083091, -1.231739572450155, 0.1208650973866179e-2, -0.5395239384953e-5];
  let y = x, tmp = x + 5.5;
  tmp -= (x + 0.5) * Math.log(tmp);
  let ser = 1.000000000190015;
  for (const v of c) ser += v / ++y;
  return -tmp + Math.log(2.5066282746310005 * ser / x);
}
function logChoose(n, k) { return logGamma(n + 1) - logGamma(k + 1) - logGamma(n - k + 1); }

/** P[Binomial(n, p) <= k] */
export function binomCdf(k, n, p) {
  if (k < 0) return 0;
  if (k >= n) return 1;
  if (p <= 0) return 1;
  if (p >= 1) return 0;
  let s = 0;
  for (let i = 0; i <= k; i++) s += Math.exp(logChoose(n, i) + i * Math.log(p) + (n - i) * Math.log1p(-p));
  return Math.min(1, s);
}

/** One-sided Clopper-Pearson upper bound on p after k successes in n trials. */
export function cpUpper(k, n, alpha) {
  if (k >= n) return 1;
  let lo = k / n, hi = 1;
  for (let i = 0; i < 80; i++) {
    const mid = (lo + hi) / 2;
    if (binomCdf(k, n, mid) > alpha) lo = mid; else hi = mid;
  }
  return hi;
}

/** Epsilon lower bound from error counts. alpha is split across the two bounds. */
export function epsLowerBound({ fp, nOut, fn, nIn, delta, alpha = 0.05 }) {
  const fprHi = cpUpper(fp, nOut, alpha / 2);
  const fnrHi = cpUpper(fn, nIn, alpha / 2);
  const a = Math.log(Math.max(0, 1 - delta - fprHi) / fnrHi);
  const b = Math.log(Math.max(0, 1 - delta - fnrHi) / fprHi);
  const eps = Math.max(0, a, b);
  return { eps: Number.isFinite(eps) ? eps : 0, fprHi, fnrHi };
}

// ---------- canary experiment ----------
export function withCanary(train, { magnitude, label }) {
  const X = train.X.map((x) => [...x, 0]);
  const y = [...train.y];
  const canary = [...new Array(train.X[0].length).fill(0), magnitude];
  return { X: [...X, canary], y: [...y, label], Xout: X, yout: y };
}

/** Score = how much the canary's own label is favoured on the canary feature. */
export function canaryScore({ W }, label) {
  const j = W[0].length - 1;
  let mean = 0;
  for (const w of W) mean += w[j];
  mean /= W.length;
  return W[label][j] - mean;
}

/** Run R in-runs and R out-runs; returns raw scores. onProgress(done, total) optional. */
export function runScores({ data, cfg, R, seed0 = 1000, canary = { magnitude: 10, label: 0 }, onProgress }) {
  const c = withCanary(data.train, canary);
  const inS = [], outS = [];
  for (let r = 0; r < R; r++) {
    const common = { classes: data.classes, ...cfg };
    inS.push(canaryScore(train({ X: c.X, y: c.y, ...common, seed: seed0 + 2 * r }), canary.label));
    outS.push(canaryScore(train({ X: c.Xout, y: c.yout, ...common, seed: seed0 + 2 * r + 1 }), canary.label));
    if (onProgress) onProgress(r + 1, R);
  }
  return { inS, outS };
}

function countAbove(arr, t) { let c = 0; for (const v of arr) if (v > t) c++; return c; }

/** Choose a threshold on the first half, bound epsilon on the second half. */
export function audit({ inS, outS, delta, alpha = 0.05 }) {
  const h = Math.floor(inS.length / 2);
  const [inA, inB, outA, outB] = [inS.slice(0, h), inS.slice(h), outS.slice(0, h), outS.slice(h)];
  const cands = [...inA, ...outA].sort((a, b) => a - b);
  let best = { eps: -1, t: 0 };
  for (const t of cands) {
    const r = epsLowerBound({ fp: countAbove(outA, t), nOut: outA.length, fn: inA.length - countAbove(inA, t), nIn: inA.length, delta, alpha });
    if (r.eps > best.eps) best = { eps: r.eps, t };
  }
  const fp = countAbove(outB, best.t), fn = inB.length - countAbove(inB, best.t);
  const res = epsLowerBound({ fp, nOut: outB.length, fn, nIn: inB.length, delta, alpha });
  return { epsLower: res.eps, threshold: best.t, fp, fn, nIn: inB.length, nOut: outB.length, tpr: 1 - fn / inB.length, fpr: fp / outB.length };
}
