"""python -m leakcheck.summary    Paired differences between blocks and every other method, from the final runs."""
import json
from pathlib import Path

import numpy as np
from scipy.stats import t

OUT = Path(__file__).resolve().parent.parent / "docs" / "results"


def summarise(name, metric="auc"):
    rows = json.loads((OUT / f"compare_{name}.json").read_text())
    rows += json.loads((OUT / f"compare_userwise_{name}.json").read_text())
    at = {(r["size"], r["eps"], r["method"]): np.array(r[metric]) for r in rows}
    out = []
    for size, eps in sorted({k[:2] for k in at if k[2] == "blocks"}):
        ours = at[size, eps, "blocks"]
        line = dict(size=size, eps=eps, blocks=ours.mean(), rows=at[size, eps, "rows"].mean(), plain=at[size, 0, "plain"].mean())
        for m in ("userwise", "whole", "cap", "even", "taper", "flat"):
            d = ours - at[size, eps, m]                                 # same seed: same training patients
            half = t.ppf(.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
            line[m] = dict(auc=at[size, eps, m].mean(), gain=d.mean(), low=d.mean() - half, high=d.mean() + half, wins=int((d > 0).sum()))
        out.append(line)
    return out


if __name__ == "__main__":
    everything = {f"{n}_{m}": summarise(n, m) for n in ("hospital", "sepsis") for m in ("auc", "auc_patient")}
    (OUT / "summary.json").write_text(json.dumps(everything, indent=1, default=float) + "\n", newline="\n")
    for name, table in everything.items():
        print("\n" + name)
        for r in table:
            print(f"{r['size']:6d} eps {r['eps']}  rows* {r['rows']:.3f} plain {r['plain']:.3f} | blocks {r['blocks']:.3f} | " + "  ".join(
                f"{m} {r[m]['auc']:.3f} ({r[m]['gain']:+.3f} [{r[m]['low']:+.3f},{r[m]['high']:+.3f}] {r[m]['wins']})"
                for m in ("userwise", "whole", "cap", "even", "taper", "flat")))
