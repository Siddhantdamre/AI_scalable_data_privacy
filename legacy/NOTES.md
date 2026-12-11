# Legacy scripts (original upload, Feb 2025)

Kept for history. None of them was run for this upgrade: TensorFlow, tensorflow-privacy,
PySyft and CleverHans are not installed, and the PySyft API they use was removed years ago.
What reading them shows:

| File | Problem |
|---|---|
| `BMDP.py` | DP-SGD on MNIST with tensorflow-privacy. tf-privacy's tutorial requires a per-example (unreduced) loss for its DP optimizers; this script passes the mean-reduced string loss `'sparse_categorical_crossentropy'`. `num_microbatches=256` must divide every batch, but 60,000 is not a multiple of 256, so the last batch of each epoch has 96 examples. Adam with lr 0.15 is far above usual DP-Adam settings. The epsilon it prints (5 epochs, sigma 1.1, batch 256, n 60,000, delta 1e-5) is 0.916; the new accountant reproduces dp_accounting's value exactly. `main.txt` was a byte-identical copy and was removed. |
| `combinedcode.py` | Calls `sy.TorchHook(tf)` (a PyTorch hook on the TensorFlow module), then trains centrally with `model.train_on_batch`, so nothing is federated. It splits MNIST into two 30,000-example halves but computes epsilon with n = 60,000. If each half were trained as its own client for 5 epochs, each example's epsilon would be 1.24, not 0.92 (`docs/results/audit.json`, `repoSettings`). |
| `SFL.py` | Federates only Alice's half (Bob's data is never used), has no aggregation step, and calls `model.get()` on a local model. `x_train` is never defined. |
| `IAAD.py` | FGSM attack and adversarial training on a `model`, `x_test` and `x_train` that the file never defines. |

The working code is now in `docs/lib/` (see the README).
