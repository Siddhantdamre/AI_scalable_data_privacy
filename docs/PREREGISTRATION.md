# Predictions, written before the final runs

2026-12-23. Written after one practice run of each training script (seed 12345, 1,000 canaries) and a simulation. The final
benchmark uses new seeds (1 to 4), pools 4,000 canaries and runs once: `python -m leakcheck.bench`. No setting changes after this commit.

Every run claims eps = 2 at delta = 1e-5. "Disproved" means the 95% lower bound on eps is above the claim.

| run | proven eps, my guess | disproved? | confidence | measured facts that should flag it |
|---|--:|---|--:|---|
| correct, one visit per person | 0.8 | no | 97% | none |
| person with 4 visits | 3.2 | yes | 85% | none: the code is right |
| person with 10 visits | 5.0 | yes | 97% | none: the code is right |
| the fix: one visit per patient | 0.8 | no | 97% | none |
| shuffled batches | 0.9 | no: the audit will miss this mistake | 90% | batch size |
| noise not scaled by clip norm | 5.0 | yes | 97% | noise |
| four workers, a quarter of the noise each | 3.0 | yes | 85% | noise |
| wrong batch size in the privacy sum | 1.7 | no: too weak | 65% | sampling rate |
| same seed every epoch | 5.0 | yes | 85% | repeated noise |
| last layer without privacy | | Opacus refuses to train | 95% | |

Also predicted: keeping one visit per patient costs less than 0.02 AUC against the correct run (confidence 75%).

---

# Predictions for the patient-level comparison

2026-12-23, 20:50 IST. Written after tuning on validation patients and before any method was scored on test patients in this comparison.
Settings are frozen in `docs/results/tuned_*.json`. The final run is `python -m leakcheck.compare final <data>`: 20 new seeds, once.
Intervals are 95% paired t intervals over seeds.

How the method got here: the first idea (`taper`, clip each row by how many rows its patient has) lost to whole-patient
sampling in tuning at every hospital setting. `blocks` was designed on validation patients after seeing why.

**Main question:** does `blocks` beat `whole` on hourly AUC, sepsis data, 2,000 patients?

| Prediction | confidence |
|---|--:|
| Sepsis, 2,000 patients: `blocks` beats `whole` at all four eps on average, by about 0.03 | 85% |
| ... and the interval excludes zero for at least three of the four | 70% |
| Sepsis, 500 patients: average gain between 0 and 0.02, mostly not resolved | 55% |
| Hospital, 2,000 patients: average gain about 0.008 | 60% |
| Hospital, all patients: `blocks` and `whole` within 0.003 of each other. No advantage | 95% |
| `blocks` beats `cap` (dropping rows) on average in all 20 settings | 85% |
| Removing the privacy bonus (`flat`) costs at least 0.005 on sepsis, 2,000 patients, eps = 8 | 70% |
| The attack does not disprove eps = 2 for a patient with 10 visits trained with `blocks` | 97% |

**Added after the final run (2026-12-23), nothing above changed:** a seventh method, `userwise` (`leakcheck/userwise.py`), was added after
these predictions were published. Three single runs had been scored on hospital test patients before tuning, while checking the code.
Outcomes are in Section 7 of [the paper](paper.html): seven right, one wrong (hospital, 2,000 patients: no gain).
