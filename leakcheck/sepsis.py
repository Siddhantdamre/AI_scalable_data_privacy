"""PhysioNet Challenge 2019 (Reyna et al. 2020, CC BY 4.0): hourly intensive-care records. Is this an hour labelled for sepsis?"""
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

URL = "https://physionet-open.s3.amazonaws.com/challenge-2019/1.0.0/training/training_set{0}/p{1:06d}.psv"
DIR = Path(__file__).resolve().parent.parent / "data" / "sepsis"
FILES = [("A", i) for i in range(1, 20644)] + [("B", i) for i in range(100001, 120001)]    # set A has gaps
# Fixed centre and width from ordinary clinical ranges, never from the data.
VITALS = dict(HR=(80, 20), O2Sat=(97, 3), Temp=(37, .8), SBP=(120, 22), MAP=(80, 15), DBP=(65, 13), Resp=(18, 5))
LABS = dict(BUN=(20, 15), Creatinine=(1.2, 1), Glucose=(120, 45), Lactate=(2, 1.5), WBC=(10, 5), Platelets=(220, 100),
            Hgb=(11, 2), Potassium=(4, .6), pH=(7.4, .07), Bilirubin_total=(1, 1.5))


def _one(job):
    for attempt in range(4):
        try:
            text = urllib.request.urlopen(URL.format(*job), timeout=30).read().decode()
            break
        except urllib.error.HTTPError as e:
            if e.code in (403, 404):
                return None
        except OSError:
            pass
    else:
        raise RuntimeError(f"could not download {job}")
    lines = text.split("\n")
    head = lines[0].strip().split("|")
    raw = np.array([[float(c) for c in ln.split("|")] for ln in lines[1:] if ln.strip()])
    col = {k: raw[:, i] for i, k in enumerate(head)}
    out = []
    for k, (mid, width) in {**VITALS, **LABS}.items():
        v, seen = col[k], ~np.isnan(col[k])
        last = np.maximum.accumulate(np.where(seen, np.arange(len(v)), -1))         # carry the last reading forward
        out.append(np.where(last >= 0, np.clip((v[last] - mid) / width, -3, 3), 0) / 2)
        out.append(last >= 0) if k in LABS else None
    out += [(col["Age"] - 60) / 20, col["Gender"], np.log1p(np.minimum(col["ICULOS"], 200)) / 4,
            np.nan_to_num(np.log1p(np.clip(-col["HospAdmTime"], 0, 500))) / 5]
    return np.stack(out, 1).astype(np.float32), col["SepsisLabel"].astype(np.float32), job[1]


def load(test_share=.2, seed=0):
    """Returns train and test as (x, y, patient). Patients never appear on both sides."""
    f = DIR / "arrays.npz"
    if not f.exists():
        DIR.mkdir(parents=True, exist_ok=True)
        with ThreadPoolExecutor(32) as ex:
            got = [r for r in ex.map(_one, FILES) if r]
        np.savez_compressed(f, x=np.concatenate([g[0] for g in got]), y=np.concatenate([g[1] for g in got]),
                            who=np.concatenate([np.full(len(g[1]), g[2]) for g in got]))
    z = np.load(f)
    x, y, who = z["x"], z["y"], z["who"]
    people = np.unique(who)
    held = np.random.default_rng(seed).permutation(people)[:int(test_share * len(people))]
    t = np.isin(who, held)
    return (x[~t], y[~t], who[~t]), (x[t], y[t], who[t])


if __name__ == "__main__":
    (x, y, who), (xt, yt, wt) = load()
    v = np.unique(np.r_[who, wt], return_counts=True)[1]
    print(len(v), "patients", v.sum(), "hours; per patient median", np.median(v), "max", v.max(), "positive", y.mean(), x.shape)
