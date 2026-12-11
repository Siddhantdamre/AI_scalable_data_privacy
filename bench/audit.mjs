// Audit benchmark: does the epsilon an implementation claims survive an attack?
// Writes docs/results/audit.json. Deterministic (seeded); ~6 min on a laptop.
//   node bench/audit.mjs            full run (R = 500 in-runs + 500 out-runs per row)
//   node bench/audit.mjs --quick    R = 40, for CI smoke tests (not committed)
import { writeFileSync, mkdirSync } from 'node:fs';
import { makeData, train, accuracy } from '../docs/lib/dpsgd.mjs';
import { runScores, audit } from '../docs/lib/audit.mjs';
import { sigmaFor, epsilon, epsilonForEpochs } from '../docs/lib/rdp.mjs';

const quick = process.argv.includes('--quick');
const R = quick ? 40 : 500;
const delta = 1e-5, q = 0.5, steps = 20, lr = 2;
const data = makeData({ sep: 0.6 });

const rows = [];
function row(name, variant, clip, claimedEps) {
  const sigma = variant === 'none' ? 0 : sigmaFor({ q, steps, delta, targetEps: claimedEps });
  const cfg = { steps, q, sigma, clip, lr, variant };
  const t0 = Date.now();
  const sc = runScores({ data, cfg, R });
  const a = audit({ ...sc, delta });
  // Accuracy of the private model on held-out data, averaged over 20 seeds.
  let acc = 0;
  for (let s = 0; s < 20; s++) acc += accuracy(train({ X: data.train.X, y: data.train.y, classes: data.classes, ...cfg, seed: 50000 + s }), data.test);
  // The epsilon the bug actually delivers: noise multiplier sigma / clip instead of sigma.
  const trueEps = variant === 'noise-no-C' ? epsilon({ q, sigma: sigma / clip, steps, delta }).eps
    : variant === 'none' ? Infinity : claimedEps;
  const r = { name, variant, clip, sigma: +sigma.toFixed(4), claimedEps: Number.isFinite(claimedEps) ? claimedEps : 'none', trueEps: Number.isFinite(trueEps) ? +trueEps.toFixed(3) : 'inf',
    auditedEpsLower: +a.epsLower.toFixed(3), tpr: +a.tpr.toFixed(3), fpr: +a.fpr.toFixed(3), testAcc: +(acc / 20).toFixed(3),
    violation: a.epsLower > claimedEps };
  rows.push(r);
  console.log(`${name.padEnd(36)} claimed ${String(claimedEps).padStart(4)}  audited >= ${r.auditedEpsLower.toFixed(2)}  acc ${r.testAcc}  ${r.violation ? 'VIOLATION' : ''}  (${((Date.now() - t0) / 1000).toFixed(0)}s)`);
}

for (const e of [1, 2, 4, 8]) row(`DP-SGD, claimed eps=${e}`, 'dpsgd', 10, e);
row('units bug (noise sigma, not sigma*C), C=1', 'noise-no-C', 1, 2);
row('units bug (noise sigma, not sigma*C), C=10', 'noise-no-C', 10, 2);
row('no DP (sanity check)', 'none', 10, Infinity);

// The repo's own BMDP.py / combinedcode.py settings, through the same accountant.
const bmdp = epsilonForEpochs({ n: 60000, batch: 256, sigma: 1.1, epochs: 5, delta });
const perClient = epsilonForEpochs({ n: 30000, batch: 256, sigma: 1.1, epochs: 5, delta });

const out = {
  setup: { delta, q, steps, lr, R, alpha: 0.05, data: 'synthetic 10-class Gaussian clusters, d=20, n=1000 (makeData({sep:0.6}))',
    canary: 'one point on an unused feature, magnitude 10, label 0', model: 'multinomial logistic regression' },
  rows,
  repoSettings: {
    bmdp: { n: 60000, batch: 256, sigma: 1.1, epochs: 5, eps: +bmdp.eps.toFixed(4), steps: bmdp.steps },
    combinedPerClient: { n: 30000, batch: 256, sigma: 1.1, epochs: 5, eps: +perClient.eps.toFixed(4), steps: perClient.steps },
  },
};
if (!quick) {
  mkdirSync(new URL('../docs/results/', import.meta.url), { recursive: true });
  writeFileSync(new URL('../docs/results/audit.json', import.meta.url), JSON.stringify(out, null, 2) + '\n');
  console.log('wrote docs/results/audit.json');
} else {
  console.log(JSON.stringify(out.repoSettings));
}
