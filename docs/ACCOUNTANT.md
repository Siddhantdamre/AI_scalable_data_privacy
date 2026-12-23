[Back to the project](../README.md)

# Does your DP-SGD give the privacy it claims?

A dependency-free DP-SGD, a Rényi-DP accountant that matches Google's `dp_accounting` to 1e-12, and an **empirical privacy audit** that proves when an implementation gives less privacy than its accountant says.

| implementation (claimed ε = 2 unless noted) | clip C | true ε | audit proves ε ≥ | test acc. |
|---|---|---|---|---|
| correct DP-SGD, claimed ε = 1 / 2 / 4 / 8 | 10 | 1 / 2 / 4 / 8 | 0.00 / 0.00 / 0.07 / 0.32 | 51.8 / 62.9 / 71.3 / 76.1% |
| units bug: noise std σ instead of σ·C | 1 | 2 | 0.00 | 78.8% |
| **units bug: noise std σ instead of σ·C** | **10** | **62.1** | **2.91 > 2 → claim refuted** | 79.4% |
| no DP (sanity check) | – | ∞ | 4.21 (ceiling for 500 runs) | 79.5% |

`npm run bench` reproduces this table exactly (`docs/results/audit.json`). Each row is 500 models trained with a planted canary and 500 without, 95% confidence. Data is synthetic (10-class Gaussian clusters, 1,000 points); the model is logistic regression.

**What the table shows**

- The audit catches a real bug class. Drawing noise with std σ instead of σ·C is harmless at C = 1, so it survives code review and unit tests: the C = 1 row is bit-for-bit identical to correct DP-SGD (pinned by a test). At C = 10 the accountant still says ε = 2, the truth is ε ≈ 62, and 1,000 training runs prove ε ≥ 2.91.
- Correct DP-SGD is never refuted, at any claimed ε.
- The non-obvious part is the gap: at a claimed ε = 8, the strongest attack here proves only ε ≥ 0.32. An attacker who sees only the final model is far weaker than the worst case DP protects against (Nasr et al. 2021 report the same gap). So **an audit can refute a claim but can never confirm one**, and a model that "passes" a membership-inference test is not thereby private.

## Quickstart

Node 22+ and nothing else.

```bash
npm test          # also runs the tests of the live page
npm run demo      # http://localhost:8080/accountant.html : accountant + live audit
npm run bench     # ~2 min, rewrites docs/results/audit.json (identical output)
```

Accountant parity with Google's library (Python):

```bash
pip install dp-accounting==0.7.0
python py/accountant_parity.py   # 160 configs, worst relative difference 2.3e-12
```

## How it works

- **`docs/lib/rdp.mjs`, accountant.** Poisson-subsampled Gaussian mechanism, RDP at integer orders 2–64, 128, 256, 512 (Mironov, Talwar, Zhang 2019), with the same RDP→(ε, δ) conversion as `dp_accounting`. Restricted to the same orders it matches `dp_accounting` 0.7.0 to 2.3e-12 over 160 configurations. Any RDP order gives a valid bound, so the missing fractional orders only make ε looser, never wrong: the JS value is between −1.3% and +52% of `dp_accounting`'s default (the large gaps are at tiny step counts).
- **`docs/lib/dpsgd.mjs`, DP-SGD.** Poisson sampling, per-example clipping, Gaussian noise, division by the expected batch size, all written out. `variant` switches to the buggy implementation or to plain SGD.
- **`docs/lib/audit.mjs`, audit** (Jagielski et al. 2020). The canary is a point whose only non-zero feature is one the real data never uses, so the weights on that feature move only because of the canary and the noise. The attacker scores the canary label's weight on that feature. A threshold is chosen on half the runs. On the other half, Clopper–Pearson upper bounds on the false-positive and false-negative rates give ε ≥ log((1 − δ − FPR) / FNR). This holds for any (ε, δ)-DP training.

## The original code

The original scripts (TensorFlow Privacy DP-SGD, a PySyft "federated" loop, CleverHans FGSM) are in [`legacy/`](../legacy/NOTES.md), with a list of what is wrong in each. None could be run: the PySyft API they use was removed long ago, and two scripts use variables they never define. Through the new accountant, `BMDP.py`'s settings (5 epochs, σ = 1.1, batch 256, n = 60,000, δ = 1e-5) give ε = 0.916. `combinedcode.py` splits the data into two 30,000-example clients but still computes ε with n = 60,000. Trained per client, each example's ε would be 1.24.

## Limitations

- Synthetic data and logistic regression only. The audit numbers are about this setup, not MNIST or deep networks.
- The audit only sees the final model, with one canary. White-box audits that see every step or insert gradient canaries come much closer to the theoretical ε (Nasr et al. 2021, 2023). [Leakcheck](../README.md), added later in this repository, does the second.
- The accountant covers Poisson sampling. Training on shuffled fixed-size batches (what `model.fit` does) is a different mechanism, and its true ε can differ from the Poisson number. The original scripts have that mismatch, and it is not measured here.
- Federated learning is not implemented. The original scripts only gestured at it.
- The RNG is a simulation RNG, not a cryptographic one. Do not use this code to protect real data.

## References

Abadi et al. 2016, *Deep Learning with Differential Privacy*. Mironov, Talwar, Zhang 2019, *Rényi Differential Privacy of the Sampled Gaussian Mechanism*. Jagielski, Ullman, Oprea 2020, *Auditing Differentially Private Machine Learning*. Nasr et al. 2021, *Adversary Instantiation: Lower Bounds for Differentially Private Machine Learning*.

MIT License.
