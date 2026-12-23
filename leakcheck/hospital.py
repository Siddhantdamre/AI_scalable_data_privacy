"""Diabetes 130-US Hospitals, 1999-2008 (UCI 296, CC BY 4.0): will this patient be back within 30 days?"""
import csv
import io
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

URL = "https://archive.ics.uci.edu/static/public/296/diabetes+130-us+hospitals+for+years+1999-2008.zip"
DIR = Path(__file__).resolve().parent.parent / "data" / "hospital"
NUMBERS = ["time_in_hospital", "num_lab_procedures", "num_procedures", "num_medications", "number_outpatient",
           "number_emergency", "number_inpatient", "number_diagnoses"]
CHOICES = ["race", "gender", "age", "admission_type_id", "discharge_disposition_id", "admission_source_id",
           "max_glu_serum", "A1Cresult", "insulin", "metformin", "change", "diabetesMed"]


def download():
    DIR.mkdir(parents=True, exist_ok=True)
    f = DIR / "diabetic_data.csv"
    if not f.exists():
        raw = urllib.request.urlopen(URL, timeout=120).read()
        f.write_bytes(zipfile.ZipFile(io.BytesIO(raw)).read("diabetic_data.csv"))
    return f


def load(test_share=.2, seed=0):
    """Returns train and test as (x, y, patient). Patients never appear on both sides."""
    cache = DIR / "arrays.npz"
    if cache.exists():
        z = np.load(cache)
        x, y, who = z["x"], z["y"], z["who"]
    else:
        with open(download(), newline="") as fh:
            rows = list(csv.DictReader(fh))
        # Fixed ranges: scaling by the data's own mean would itself leak a little.
        cols = [np.log1p([float(r[k]) for r in rows]) / 4 for k in NUMBERS]
        for k in CHOICES:
            v = np.array([r[k] for r in rows])
            cols += [(v == c).astype(float) for c in sorted(set(v)) if (v == c).mean() > .005]
        x = np.stack(cols, 1).astype(np.float32)
        y = np.array([r["readmitted"] == "<30" for r in rows], np.float32)
        who = np.array([int(r["patient_nbr"]) for r in rows])
        np.savez_compressed(cache, x=x, y=y, who=who)
    people = np.unique(who)
    held = np.random.default_rng(seed).permutation(people)[:int(test_share * len(people))]
    t = np.isin(who, held)
    return (x[~t], y[~t], who[~t]), (x[t], y[t], who[t])
