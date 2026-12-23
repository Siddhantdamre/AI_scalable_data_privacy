"""Private training that protects whole patients and keeps all their rows. Runs in under a minute, no download.

python examples/protect_patients.py
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import torch
from opacus.grad_sample import GradSampleModule
from opacus.optimizers import DPOptimizer
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from leakcheck.fast import roc_auc
from leakcheck.patient import PatientBudget, epsilon

warnings.filterwarnings("ignore", message="Full backward hook")
torch.manual_seed(0)
rng = np.random.default_rng(0)

# Made-up hospital: 2,000 patients with 1 to 60 rows each. The last 400 patients are held out.
rows_each = rng.integers(1, 61, 2000)
patient = np.repeat(np.arange(2000), rows_each)
x = rng.normal(size=(len(patient), 10)) + rng.normal(size=(2000, 10))[patient]
y = (x @ np.linspace(-1, 1, 10) + rng.normal(size=len(patient)) * 2 > 2).astype(float)
x, y = torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)
train = np.flatnonzero(patient < 1600)
test = np.flatnonzero(patient >= 1600)

RATE, STEPS, CLIP, EPS = 1 / 50, 250, 1.0, 2.0
budget = PatientBudget(patient[train], eps=EPS, rate=RATE, steps=STEPS, block=15)

model = GradSampleModule(nn.Sequential(nn.Linear(10, 32), nn.Tanh(), nn.Linear(32, 1)))
opt = DPOptimizer(torch.optim.SGD(model.parameters(), lr=1.0), noise_multiplier=budget.sigma, max_grad_norm=CLIP,
                  expected_batch_size=budget.expected)
for rows in budget.batches(seed=0):
    out = model(x[train[rows]]).squeeze(-1)
    nn.functional.binary_cross_entropy_with_logits(out, y[train[rows]]).backward()
    budget.pool(model, rows, CLIP)          # the only extra line in the loop
    opt.step()
    opt.zero_grad()

with torch.no_grad():
    auc = roc_auc(y[test].numpy(), model(x[test]).squeeze(-1).numpy())
print(f"Promise to every patient      ε = {EPS}")
print(f"Rows kept                     {len(train):,} of {len(train):,}")
print(f"Ordinary training, same noise ε = {epsilon(budget.sigma, RATE, STEPS, 60):.0f} for a patient with 60 rows")
print(f"AUC on new patients           {auc:.3f}")
