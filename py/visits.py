"""True eps for a patient with v visits, and how many patients have v visits. Writes docs/results/visits.json."""
import collections
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from true_epsilon import SIGMA, run

GRID = [1, 2, 3, 4, 6, 10, 20, 40]

if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    with open(root / "data/hospital/diabetic_data.csv", newline="") as fh:
        per = collections.Counter(collections.Counter(r["patient_nbr"] for r in csv.DictReader(fh)).values())
    with ProcessPoolExecutor(2) as ex:
        e = dict(zip(GRID, ex.map(run, [(SIGMA, v) for v in GRID])))
    (root / "docs/results/visits.json").write_text(json.dumps(dict(
        claimed=2.0, eps=e, patients={v: per[v] for v in sorted(per)})) + "\n", newline="\n")
