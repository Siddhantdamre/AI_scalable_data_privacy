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
