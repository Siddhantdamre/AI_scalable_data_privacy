"""python -m leakcheck.bench   Train and audit all ten runs, four times each (about 3 minutes on 8 cores)."""
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .audit import epsilon_lower_bound
from .runs import DELTA, RUNS, train

SEEDS = (1, 2, 3, 4)
OUT = Path(__file__).resolve().parent.parent / "docs" / "results"


def job(a):
    kind, seed = a
    if kind == "plain":
        return kind, train("correct", seed, audit=False, private=False)
    try:
        return kind, train(kind, seed)
    except ValueError as e:
        return kind, dict(refused=str(e).split(".")[0])


def main():
    runs = {}
    with ProcessPoolExecutor(8) as ex:
        for kind, r in ex.map(job, [(k, s) for k in [*RUNS, "plain"] for s in SEEDS]):
            runs.setdefault(kind, []).append(r)
    true = json.loads((OUT / "true_epsilon.json").read_text())
    out = dict(delta=DELTA, seeds=len(SEEDS), plain_auc=[r["auc"] for r in runs.pop("plain")], runs={})
    for kind, rs in runs.items():
        if "refused" in rs[0]:
            out["runs"][kind] = dict(about=RUNS[kind], refused=rs[0]["refused"])
            continue
        # Each canary's coin flip affects only its own run, so the four runs pool into one audit.
        s, inc = np.concatenate([r["scores"] for r in rs]), np.concatenate([r["included"] for r in rs])
        b = epsilon_lower_bound(s, inc, DELTA)
        claimed = max(r["claimed"] for r in rs)
        out["runs"][kind] = dict(
            about=RUNS[kind], claimed=claimed, proven=b["eps"], guesses=b["guesses"], correct=b["correct"],
            disproved=b["eps"] > claimed, true=true.get(kind), auc=[r["auc"] for r in rs],
            claimed_noise=rs[0]["claimed_noise"], noise=float(np.mean([r["noise"] for r in rs])),
            claimed_rate=rs[0]["claimed_rate"], rate=float(np.mean([r["rate"] for r in rs])),
            rows=rs[0]["rows"], steps=rs[0]["steps"], most_rows_per_patient=rs[0]["checks"]["many_rows"],
            checks={k: all(r["checks"][k] for r in rs) for k in ("fixed_batches", "repeated_noise", "low_noise", "wrong_rate")})
    (OUT / "hospital.json").write_text(json.dumps(out, indent=1) + "\n", newline="\n")
    for k, r in out["runs"].items():
        print(f"{k:13s}", "refused: " + r["refused"] if "refused" in r else
              f"claimed {r['claimed']:.2f}  proven {r['proven']:.2f}  {'DISPROVED' if r['disproved'] else '-':10s}"
              f"true {r['true']}  AUC {np.mean(r['auc']):.3f}  flags {[c for c, v in r['checks'].items() if v]}")
    print("without privacy: AUC", np.round(np.mean(out["plain_auc"]), 3))


if __name__ == "__main__":
    main()
