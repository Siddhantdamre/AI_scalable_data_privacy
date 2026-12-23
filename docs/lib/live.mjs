// The privacy attack, step by step, in the browser. Only the made-up people's own weights are simulated:
// the noise on them is exactly what DP-SGD adds, so this is the real mechanism, not an animation of it.

export const RATE = 1 / 51, STEPS = 255, EPOCH = 51, SIGMA = 1.079, DELTA = 1e-5;
export const GUESSES = [20, 50, 100, 200, 500, 1000];

export const MISTAKES = {
  none: { name: 'None: correct code', sigma: 1 },
  noise_units: { name: 'Noise in the wrong units', sigma: 1 / 4 },
  workers: { name: 'Noise split across 4 workers', sigma: 1 / 2 },
  same_seed: { name: 'Same random seed every epoch', sigma: 1, repeat: true },
  shuffled: { name: 'Shuffled batches', sigma: 1, shuffle: true },
};

export function rng(seed) {
  let a = seed >>> 0;
  const u = () => {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  let spare = null;
  const normal = () => {
    if (spare !== null) { const s = spare; spare = null; return s; }
    const r = Math.sqrt(-2 * Math.log(1 - u())), th = 2 * Math.PI * u();
    spare = r * Math.sin(th);
    return r * Math.cos(th);
  };
  return { u, normal };
}

// ---------- statistics (same test as leakcheck/audit.py) ----------
const LF = [0];
const logFact = (n) => { while (LF.length <= n) LF.push(LF[LF.length - 1] + Math.log(LF.length)); return LF[n]; };
export const logPmf = (k, n, p) => logFact(n) - logFact(k) - logFact(n - k) + k * Math.log(p) + (n - k) * Math.log1p(-p);

export function pValue(m, r, v, eps, delta) {
  if (v <= 0) return 1;
  const q = 1 / (1 + Math.exp(-eps));
  let tail = 0, sum = 0, slack = 0;
  for (let k = r; k >= v; k--) tail += Math.exp(q === 1 ? (k === r ? 0 : -Infinity) : logPmf(k, r, q));
  for (let i = 1; i <= v; i++) { sum += Math.exp(logPmf(v - i, r, q)); slack = Math.max(slack, sum / i); }
  return Math.min(1, tail + slack * delta * 2 * m);
}

export function lowerBound(scores, included, delta = DELTA, confidence = 0.95) {
  const m = scores.length, order = Array.from(scores.keys()).sort((a, b) => scores[a] - scores[b] || a - b);
  const sizes = GUESSES.filter((r) => r <= m), level = (1 - confidence) / sizes.length;
  let best = { eps: 0, guesses: 0, correct: 0 };
  for (const r of sizes) {
    let v = 0;
    for (let i = 0; i < r / 2; i++) v += (included[order[m - 1 - i]] ? 1 : 0) + (included[order[i]] ? 0 : 1);
    if (pValue(m, r, v, 0, delta) >= level || pValue(m, r, v, best.eps, delta) >= level) continue;
    let lo = best.eps, hi = 12;
    for (let k = 0; k < 24; k++) { const mid = (lo + hi) / 2; if (pValue(m, r, v, mid, delta) < level) lo = mid; else hi = mid; }
    if (lo > best.eps) best = { eps: lo, guesses: r, correct: v };
  }
  return best;
}

// ---------- the training run, seen from the made-up people's weights ----------
export class Run {
  constructor({ people = 4000, visits = 1, mistake = 'none', seed = 1 } = {}) {
    Object.assign(this, { people, visits, kind: MISTAKES[mistake], t: 0 });
    this.r = rng(seed);
    this.sigma = SIGMA * this.kind.sigma;
    this.included = Uint8Array.from({ length: people }, () => (this.r.u() < 0.5 ? 1 : 0));
    this.scores = new Float64Array(people);
    this.last = new Float64Array(people);             // what the attacker saw in the latest step
    const top = Math.min(visits, 8);
    this.logp = Array.from({ length: top + 1 }, (_, j) => logPmf(j, visits, RATE));
    if (this.kind.repeat) { this.noise = []; this.first = []; }
    if (this.kind.shuffle) this.slot = new Uint8Array(people * visits);
  }
  get done() { return this.t >= STEPS; }

  step() {
    if (this.done) return;
    const { r, sigma, people, visits, kind } = this, pos = this.t % EPOCH, late = this.t >= EPOCH;
    if (kind.shuffle && pos === 0) for (let i = 0; i < this.slot.length; i++) this.slot[i] = Math.floor(r.u() * EPOCH);
    if (kind.repeat && !late) { this.noise.push(Float64Array.from({ length: people }, () => sigma * r.normal())); this.first.push(new Float64Array(people)); }
    for (let i = 0; i < people; i++) {
      let hits = 0;
      if (this.included[i]) for (let v = 0; v < visits; v++) hits += kind.shuffle ? (this.slot[i * visits + v] === pos ? 1 : 0) : r.u() < RATE ? 1 : 0;
      const x = hits + (kind.repeat ? this.noise[pos][i] : sigma * r.normal());
      this.last[i] = x;
      if (kind.repeat && late) {
        // The same noise twice: subtract, and it is gone.
        if (this.t === EPOCH && pos === 0) this.scores.fill(0);
        this.scores[i] = Math.max(this.scores[i], Math.abs(x - this.first[pos][i]));
        continue;
      }
      if (kind.repeat) this.first[pos][i] = x;
      let best = -Infinity;
      const terms = this.logp.map((lp, j) => { const s = lp + (j * x - (j * j) / 2) / (sigma * sigma); if (s > best) best = s; return s; });
      let sum = 0;
      for (const s of terms) sum += Math.exp(s - best);
      this.scores[i] += best + Math.log(sum);
    }
    this.t++;
  }
  audit() { return lowerBound(this.scores, this.included); }
}
