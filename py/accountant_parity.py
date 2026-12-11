"""Check the JS accountant (docs/lib/rdp.mjs) against Google's dp_accounting.

    pip install dp-accounting==0.7.0
    python py/accountant_parity.py

Both sides use the same integer RDP orders, so they must agree to ~1e-9 (the check).
For information it also prints the gap to dp_accounting's default order set (which
adds fractional orders and 1024, but not 64). Any RDP order gives a valid bound, so a
different order set changes how tight epsilon is, not whether it is correct.
"""
import json
import logging
import pathlib
import subprocess
import sys

import dp_accounting as dpa
from dp_accounting.rdp import rdp_privacy_accountant as rdp

ROOT = pathlib.Path(__file__).resolve().parents[1]
ORDERS = list(range(2, 65)) + [128, 256, 512]
GRID = [
    {"q": q, "sigma": s, "steps": t, "delta": d}
    for q in (0.001, 256 / 60000, 0.01, 0.1, 0.5)
    for s in (0.6, 1.1, 2.0, 5.0)
    for t in (1, 100, 1171, 10000)
    for d in (1e-5, 1e-6)
]

JS = """
import { epsilon } from './docs/lib/rdp.mjs';
let s = ''; process.stdin.on('data', d => s += d).on('end', () => {
  console.log(JSON.stringify(JSON.parse(s).map(g => epsilon(g).eps)));
});
"""


def reference(g, orders=ORDERS):
    acc = rdp.RdpAccountant(orders)
    acc.compose(dpa.PoissonSampledDpEvent(g["q"], dpa.GaussianDpEvent(g["sigma"])), g["steps"])
    return acc.get_epsilon(g["delta"])


def main():
    logging.getLogger("absl").setLevel(logging.ERROR)  # fractional-order convergence warnings
    out = subprocess.run(["node", "--input-type=module", "-e", JS], input=json.dumps(GRID),
                         capture_output=True, text=True, cwd=ROOT, check=True).stdout
    js = json.loads(out)
    worst, gaps = 0.0, []
    for g, e in zip(GRID, js):
        ref = reference(g)
        worst = max(worst, abs(e - ref) / max(1.0, ref))
        default = reference(g, None)
        gaps.append((e - default) / max(1e-12, default))
    print(f"{len(GRID)} configs, worst relative difference vs dp_accounting (same orders): {worst:.2e}")
    print(f"vs dp_accounting default orders: JS eps is {min(gaps):+.2%} to {max(gaps):+.2%} of the default")
    if worst > 1e-6:
        sys.exit(1)


if __name__ == "__main__":
    main()
