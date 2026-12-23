"""Ten ways to train the same hospital model with Opacus: one correct, one fixed, eight with a real mistake.

Every run CLAIMS the same privacy, computed the way its author would compute it.
"""
import time
import warnings
from itertools import islice

import numpy as np
import torch
from opacus import PrivacyEngine
from opacus.accountants import RDPAccountant
from opacus.accountants.utils import get_noise_multiplier
from opacus.grad_sample import GradSampleModule
from opacus.optimizers import DPOptimizer
from torch import nn

from .audit import Auditor, Canary, canary_loss
from .fast import roc_auc
from .hospital import load
from .patient import PatientBudget

warnings.filterwarnings("ignore")
CLAIM, DELTA, EPOCHS, RATE, CANARIES = 2.0, 1e-5, 5, .02, 1000
LR, PLAIN_LR = 4.0, 2.0            # chosen on validation patients carved out of the training set

RUNS = {
    "correct": "Opacus defaults, one visit per person",
    "visits4": "Nothing wrong in the code, but the person has 4 visits",
    "visits10": "Nothing wrong in the code, but the person has 10 visits",
    "blocks10": "The person has 10 visits, trained with PatientBudget (blocks of 3)",
    "one_visit": "The fix: keep one random visit per patient before training",
    "shuffled": "Shuffled batches, privacy computed for random sampling",
    "noise_units": "Noise not multiplied by the clip norm (clip norm 4)",
    "workers": "Four workers each add a quarter of the noise",
    "accumulation": "Privacy computed from the small batch, not the accumulated one",
    "same_seed": "Random seed reset every epoch, so the noise repeats",
    "bare_layer": "The last layer is trained by an ordinary optimizer",
}
VISITS = {"visits4": 4, "visits10": 10, "blocks10": 10}


def spent(sigma, rate, steps):
    a = RDPAccountant()
    a.history = [(sigma, rate, steps)]
    return float(a.get_epsilon(DELTA))


def train(kind, seed, audit=True, private=True, max_steps=None):
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    t0 = time.time()
    (x, y, who), (xt, yt, _) = load()
    if kind == "one_visit":
        order = np.random.default_rng(seed).permutation(len(who))
        keep = order[np.unique(who[order], return_index=True)[1]]
        x, y, who = x[keep], y[keep], who[keep]
    auditor = Auditor(CANARIES, VISITS.get(kind, 1), seed) if audit else None
    tags = auditor.tags() if audit else np.array([], int)
    n = len(x) + len(tags)
    data = torch.utils.data.TensorDataset(
        torch.from_numpy(np.vstack([x, np.zeros((len(tags), x.shape[1]), np.float32)])),
        torch.from_numpy(np.concatenate([y, np.zeros(len(tags), np.float32)])),
        torch.from_numpy(np.concatenate([np.full(len(x), -1), tags]).astype(np.int64)))
    batch = round(RATE * n)
    loader = torch.utils.data.DataLoader(data, batch_size=batch, shuffle=True)
    steps = EPOCHS * len(loader)
    sigma = get_noise_multiplier(target_epsilon=CLAIM, target_delta=DELTA, sample_rate=1 / len(loader), steps=steps,
                                 accountant="rdp")
    clip, used, claimed_rate, budget = 1.0, sigma, 1 / len(loader), None
    if kind == "blocks10":
        budget = PatientBudget(np.concatenate([who, -1 - tags]), CLAIM, 1 / len(loader), steps, DELTA, block=3, seed=seed)
        sigma = used = budget.sigma
        if audit:
            auditor.visits, auditor.weight = 4, budget.weight[budget.block[-1]]       # 10 visits make 4 blocks
    if kind == "noise_units":
        clip, used = 4.0, sigma / 4               # adds sigma instead of sigma * clip
    if kind == "workers":
        used = sigma * np.sqrt(4 * (1 / 4) ** 2)  # sum of four independent shares of sigma / 4
    if kind == "accumulation":
        claimed_rate /= 4
        sigma = used = get_noise_multiplier(target_epsilon=CLAIM, target_delta=DELTA, sample_rate=claimed_rate,
                                            steps=steps, accountant="rdp")
    model = Canary(nn.Sequential(nn.Linear(x.shape[1], 32), nn.Tanh(), nn.Linear(32, 1)), CANARIES)
    last = list(model.model[2].parameters())
    bare = torch.optim.SGD(last, lr=LR) if kind == "bare_layer" else None
    handled = [p for p in model.parameters() if bare is None or not any(p is q for q in last)]
    opt = torch.optim.SGD(handled, lr=(LR if private else PLAIN_LR) / clip)
    noise = torch.Generator().manual_seed(seed + 999)
    if budget:
        net = GradSampleModule(model)
        opt = DPOptimizer(opt, noise_multiplier=used, max_grad_norm=clip, expected_batch_size=budget.expected, generator=noise)
        plan = budget.batches(seed)
    elif private:
        net, opt, loader = PrivacyEngine(accountant="rdp").make_private(
            module=model, optimizer=opt, data_loader=loader, noise_multiplier=used, max_grad_norm=clip,
            poisson_sampling=kind != "shuffled", noise_generator=noise)
    else:
        net = model
    bce = nn.BCEWithLogitsLoss(reduction="none")
    done = 0
    for _ in range(EPOCHS):
        if kind == "same_seed":
            noise.manual_seed(seed + 999)
        for batch in (data[rows] + (rows,) for rows in islice(plan, len(loader))) if budget else loader:
            xb, yb, tb = batch[:3]
            opt.zero_grad()
            if bare:
                bare.zero_grad()
            out, c = net(xb, tb)
            loss = canary_loss(bce(out.squeeze(-1), yb), c, tb)
            loss.backward()
            if budget:
                budget.pool(net, batch[3], clip)
            opt.step()
            if bare:
                bare.step()
            if audit:
                auditor.watch(model, clip, opt.expected_batch_size, len(xb))
            done += 1
            if max_steps and done >= max_steps:
                break
    with torch.no_grad():
        auc = roc_auc(yt, model.model(torch.from_numpy(xt)).squeeze(-1).numpy())
    if not audit:
        return dict(auc=auc)
    noise_seen, rate_seen = auditor.measured_noise(), auditor.measured_rate(n)
    return dict(
        auc=auc, seconds=time.time() - t0, steps=done, rows=n,
        claimed=CLAIM if budget else spent(sigma, claimed_rate, done), claimed_noise=float(sigma), claimed_rate=claimed_rate,
        noise=noise_seen, rate=rate_seen, scores=auditor.scores(noise_seen, rate_seen).tolist(),
        included=auditor.included.tolist(),
        checks=dict(fixed_batches=auditor.fixed_batches(), repeated_noise=auditor.repeated_noise(),
                    low_noise=noise_seen < .9 * sigma, wrong_rate=rate_seen > 1.2 * claimed_rate,
                    many_rows=int(np.unique(who, return_counts=True)[1].max())))
