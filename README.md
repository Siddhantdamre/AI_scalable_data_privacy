# Leakcheck: does your private AI training keep its promise?

[![CI](https://github.com/Siddhantdamre/AI_scalable_data_privacy/actions/workflows/ci.yml/badge.svg)](https://github.com/Siddhantdamre/AI_scalable_data_privacy/actions/workflows/ci.yml)

**[Try the live attack in your browser](https://siddhantdamre.github.io/AI_scalable_data_privacy/)**

[![4,000 made-up patients split into two groups as the attack exposes who was in the training data](docs/media/attack.jpg)](https://siddhantdamre.github.io/AI_scalable_data_privacy/)

Private training (DP-SGD) adds noise so that nobody can tell whether your record was used. It comes with a number, ε (epsilon), that limits how much can leak. Smaller is safer.

Leakcheck attacks a training run and proves how much it really leaks. It needs one run, not hundreds. It also fixes the leak it finds most often: privacy that covers *visits* but not *patients*.

**Read the paper: Keep Every Visit** ([web](https://siddhantdamre.github.io/AI_scalable_data_privacy/paper.html), [PDF](docs/paper.pdf))

## What it found

**Correct code can still break the promise.** Standard tools protect each *row*. A hospital has one row per visit, so a patient who returns often has many rows. For a model promising ε = 2 on real hospital data:

| Visits by one patient | True ε for that patient | Patients with at least this many |
|--:|--:|--:|
| 1 | 1.7 | 71,518 |
| 2 | 3.7 | 16,773 |
| 4 | 8.2 | 3,011 |
| 10 | 25.1 | 139 |
| 40 | 175.9 | 1 |

There is no bug to find in that code. The accounting is right for visits and wrong for people.

## The fix: keep every visit

The usual repair is to delete rows until each patient has only a few. Leakcheck keeps them all. It splits each patient's rows into a few **blocks**, samples the blocks separately, and gives each block the largest weight that keeps the whole patient inside the promise.

| Patient with 10 visits, promise ε = 2 | True ε | Proven by the attack | AUC |
|---|--:|--:|--:|
| Ordinary private training | 25.1 | 4.7, **broken** | 0.658 |
| Blocks | 2.0 | 0.8, not disproved | 0.659 |

On intensive-care records (2,000 patients, about 38 hours each, same promise to every patient):

![Accuracy of four ways to protect patients, at four privacy levels](docs/media/accuracy.png)

- **Against deleting rows:** blocks were better in all 20 settings tested, by 0.009 to 0.106 AUC.
- **Against sampling whole patients:** better by 0.012 to 0.029 on the sepsis data shown, no better on the hospital data.
- **When each patient is scored once instead of every hour:** no better, and slightly worse at ε = 8. Sample whole patients in that case.

Try it on made-up patients (under a minute), then copy the loop into your Opacus code:

```bash
python examples/protect_patients.py
```

## Checking real training setups

**Ten real training setups, all promising ε = 2.** Each trained on public hospital records with the [Opacus](https://github.com/meta-pytorch/opacus) library. Each row pools four training runs with different seeds.

| Training setup | ε proven, at least | Promise | What gave it away |
|---|--:|---|---|
| Correct, 1 visit per patient | 0.6 | not disproved | |
| Correct, 4 visits | 2.7 | **broken** | only the attack |
| Correct, 10 visits | 4.7 | **broken** | only the attack |
| The fix: keep one visit per patient | 0.5 | not disproved | |
| Shuffled batches | 0.6 | not disproved | batch size never varies |
| Noise in the wrong units | 4.7 | **broken** | attack, and too little noise |
| Noise split across 4 workers | 2.2 | **broken** | attack, and too little noise |
| Wrong batch size in the privacy sum | 1.1 | not disproved | records used more often than claimed |
| Same random seed every epoch | 4.6 | **broken** | attack, and repeated noise |
| One layer trained without privacy | | | Opacus refused to run it |

The fix has a price. Keeping one visit per patient lowered AUC from 0.658 to 0.627. Without any privacy it was 0.670.

## Check your own training

```bash
git clone https://github.com/Siddhantdamre/AI_scalable_data_privacy
cd AI_scalable_data_privacy
pip install torch opacus scipy
python examples/check_my_training.py --rows 10
```

```
Promised leak, at most   2.0
Proven leak, at least    4.2   (499 of 500 guesses right)
Noise needed / measured  1.08 / 1.12
Batches                  random, as they should be
Noise reused             no

PROMISE BROKEN
```

The [example](examples/check_my_training.py) is an ordinary Opacus loop. The lines the audit adds are marked `(+)`, so you can copy them into yours.

## How it works

1. **Plant 1,000 made-up people.** A coin flip decides who joins the training data. Each owns one extra weight in the model, so they do not disturb each other or your real rows.
2. **Watch the noisy updates.** Score each person by how likely the updates are if they were in the data.
3. **Guess, then count.** Guess only on the most and least suspicious people. If ε were really 2, too many correct guesses would be nearly impossible. That gives a lower limit on ε with 95% confidence, using the one-run method of [Steinke, Nasr and Jagielski (2023)](https://arxiv.org/abs/2305.08846).
4. **Check the run itself.** Measure the noise, how often records are used, whether batch sizes vary and whether noise repeats. This catches mistakes the attack is too weak to prove.

True ε values come from Google's `dp_accounting`. The [live page](https://siddhantdamre.github.io/AI_scalable_data_privacy/) runs the same attack on simulated noisy updates. The table above comes from real training.

## Earlier work in this repository

A slower audit that trains 1,000 small models, plus a [privacy accountant](docs/ACCOUNTANT.md) that matches Google's `dp_accounting` to 1e-12. One bug, noise in the wrong units, claimed ε = 2:

| Clip size | True ε | ε proven by 1,000 runs |
|--:|--:|---|
| 1 | 2 | 0.00: the bug is harmless here |
| 10 | **62.1** | 2.91 > 2 → claim refuted |

## Limits

- **Passing is not proof of safety.** The audit can disprove a promise, never confirm one. It proved 0.6 where the truth was 1.7.
- **The attacker is strong.** They see every noisy update, which is what ε is meant to cover. Someone who sees only the finished model learns less.
- **Small model.** These are small networks on tabular data, trained on a CPU. Large models are untested.
- **One prediction was wrong.** I [wrote down predictions](docs/PREREGISTRATION.md) before the final runs. All ten outcomes were right, but I expected the one-visit fix to cost under 0.02 AUC and it cost 0.031.

## Reproduce everything

```bash
python -m unittest discover -s tests   # Python tests, no download
npm test                               # browser engine tests, Node 22+
npm run demo                           # the live page at http://localhost:8080
python -m leakcheck.bench              # the attack on every setup; downloads the hospital data first
python -m leakcheck.compare final sepsis    # the paper's comparison; downloads the sepsis data first
python -m leakcheck.summary            # its table of differences
python paper/build.py                  # rebuilds the paper from the results
```

| Path | What is there |
|---|---|
| [`leakcheck/`](leakcheck) | the audit, the patient-level fix, both data loaders and all experiments |
| [`paper/`](paper) | the paper's source, figures and build script |
| [`examples/`](examples) | an audited training loop to copy from |
| [`docs/`](docs) | the live page and every result as JSON |
| [`py/`](py) | exact ε values from `dp_accounting` |
| [`docs/ACCOUNTANT.md`](docs/ACCOUNTANT.md) | earlier work: a privacy accountant and a 1,000-model audit |
| [`legacy/`](legacy/NOTES.md) | the original scripts this project grew from |

## Credits

Data: [Diabetes 130-US Hospitals, 1999-2008](https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008), UCI Machine Learning Repository, CC BY 4.0. [PhysioNet Challenge 2019](https://physionet.org/content/challenge-2019/1.0.0/) (sepsis), CC BY 4.0. Both are de-identified, and neither is stored in this repository.

Related work: Ganesh 2024 and Charles et al. 2024 on exact accounting for people with several rows, Epasto et al. 2020 on weighting them; Jagielski et al. 2020 and Nasr et al. 2021 on auditing private training; Tramèr et al. 2022, *Debugging Differential Privacy*; Chua et al. 2024 on shuffled batches.

MIT License.
