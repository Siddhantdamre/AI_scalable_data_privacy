import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';

const read = (f) => readFileSync(new URL(`../docs/${f}`, import.meta.url), 'utf8');

test('the live page has a name for every setup and every check in the results', () => {
  const page = read('index.html'), { runs } = JSON.parse(read('results/hospital.json'));
  const keys = (name) => [...page.match(new RegExp(`const ${name} = \\{(.*?)\\};`, 's'))[1].matchAll(/(\w+): '/g)].map((m) => m[1]);
  assert.deepEqual(Object.keys(runs).filter((k) => !keys('names').includes(k)), []);
  assert.deepEqual([...new Set(Object.values(runs).flatMap((r) => Object.keys(r.checks ?? {})))].filter((k) => !keys('flag').includes(k)), []);
});
