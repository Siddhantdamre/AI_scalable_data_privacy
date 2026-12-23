import test from 'node:test';
import assert from 'node:assert/strict';
import { Run, pValue, lowerBound } from '../docs/lib/live.mjs';
const finish = (o) => { const r = new Run(o); while (!r.done) r.step(); return { run: r, eps: r.audit().eps }; };

test('p-values match leakcheck/audit.py', () => {
  const want = [0.003295280776279, 0.001582599905923, 0.005799968426044, 0.030209552232680];
  [[200, 146, 0.5], [1000, 990, 3], [20, 20, 0], [500, 498, 4.2]].forEach(([r, v, e], i) => assert.ok(Math.abs(pValue(4000, r, v, e, 1e-5) - want[i]) < 1e-12));
});
test('correct training is never disproved, over 20 runs', () => {
  for (let seed = 1; seed <= 20; seed++) assert.ok(finish({ seed }).eps < 1.703);
});
test('what the page shows: visits and reused noise break the promise, shuffling does not show', () => {
  for (let seed = 1; seed <= 5; seed++) {
    assert.ok(finish({ visits: 10, seed }).eps > 4);
    assert.ok(finish({ mistake: 'same_seed', seed }).eps > 4);
    assert.ok(finish({ mistake: 'noise_units', seed }).eps > 3);
    assert.ok(finish({ mistake: 'shuffled', seed }).eps < 2);
  }
});
test('random scores prove nothing', () => {
  assert.ok(lowerBound(Float64Array.from({ length: 1000 }, (_, i) => (i * 7919) % 1009), Uint8Array.from({ length: 1000 }, (_, i) => i % 2)).eps < 1);
});
