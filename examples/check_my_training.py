"""Audit an ordinary Opacus training loop. Runs in well under a minute, no download.

    pip install torch opacus scipy
    python examples/check_my_training.py              one row per person: the promise holds
    python examples/check_my_training.py --rows 10    ten rows per person: it does not
    python examples/check_my_training.py --noise 0.4  too little noise: caught twice

Lines marked (+) are the only ones the audit adds to your own code.
"""
import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import torch
from opacus import PrivacyEngine
from opacus.accountants.utils import get_noise_multiplier
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from leakcheck import Auditor, Canary, canary_loss, epsilon_lower_bound  # noqa: E402

warnings.filterwarnings("ignore")
PROMISE, DELTA, EPOCHS, CLIP = 2.0, 1e-5, 5, 1.0


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--rows", type=int, default=1, help="rows per person")
    a.add_argument("--noise", type=float, default=1.0, help="share of the required noise that is really added")
    a.add_argument("--seed", type=int, default=0)
    a = a.parse_args()
    torch.manual_seed(a.seed)

    # Your data. Here: 20,000 made-up people with 10 measurements and a yes/no outcome.
    x = torch.randn(20000, 10)
    y = (x[:, 0] - x[:, 1] + torch.randn(20000) > 0).float()

    auditor = Auditor(canaries=1000, visits=a.rows, seed=a.seed)                         # (+)
    tag = torch.from_numpy(auditor.tags())                                               # (+)
    x = torch.cat([x, torch.zeros(len(tag), 10)])                                        # (+)
    y = torch.cat([y, torch.zeros(len(tag))])                                            # (+)
    tags = torch.cat([torch.full((20000,), -1), tag])                                    # (+)

    data = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x, y, tags), batch_size=len(x) // 50)
    sigma = get_noise_multiplier(target_epsilon=PROMISE, target_delta=DELTA, sample_rate=1 / len(data),
                                 steps=EPOCHS * len(data), accountant="rdp")
    model = Canary(nn.Sequential(nn.Linear(10, 16), nn.Tanh(), nn.Linear(16, 1)), 1000)  # (+) wraps your model
    net, opt, data = PrivacyEngine(accountant="rdp").make_private(
        module=model, optimizer=torch.optim.SGD(model.parameters(), lr=1.0), data_loader=data,
        noise_multiplier=sigma * a.noise, max_grad_norm=CLIP)

    for _ in range(EPOCHS):
        for xb, yb, tb in data:
            opt.zero_grad()
            out, push = net(xb, tb)
            loss = nn.functional.binary_cross_entropy_with_logits(out.squeeze(-1), yb, reduction="none")
            canary_loss(loss, push, tb).backward()                                       # (+) adds the canaries
            opt.step()
            auditor.watch(model, CLIP, opt.expected_batch_size, len(xb))                 # (+)

    noise, rate = auditor.measured_noise(), auditor.measured_rate(len(x))
    proven = epsilon_lower_bound(auditor.scores(noise, rate), auditor.included, DELTA)
    print(f"Promised leak, at most   {PROMISE:.1f}")
    print(f"Proven leak, at least    {proven['eps']:.1f}   ({proven['correct']} of {proven['guesses']} guesses right)")
    print(f"Noise needed / measured  {sigma:.2f} / {noise:.2f}{'   TOO LOW' if noise < .9 * sigma else ''}")
    print(f"Batches                  {'FIXED SIZE: shuffled, not random' if auditor.fixed_batches() else 'random, as they should be'}")
    print(f"Noise reused             {'YES' if auditor.repeated_noise() else 'no'}")
    print("\nPROMISE BROKEN" if proven["eps"] > PROMISE else "\nPromise not disproved")
    return proven["eps"]


if __name__ == "__main__":
    main()
