"""Alsiö et al. (2019) rat spatial probabilistic reversal learning: trial table in the
common format.

Data: Alsiö, Phillips, Sala-Bayo, Nilsson, Calafat-Pla, Rizwand, Plumbridge, Lopez-Cruz,
Dalley, Cardinal, Mar & Robbins, "Research data supporting Dopamine D2-like receptor
stimulation blocks negative feedback in visual and spatial reversal learning in the rat",
Apollo, University of Cambridge, doi:10.17863/CAM.80290, licence CC-BY 4.0.  File
``Alsio_2019_quinpirole_PRL.csv`` (cohort VI) from ``Alsio 2019 Psychopharm.zip``.

Cite: Alsiö, J. et al. (2019).  Dopamine D2-like receptor stimulation blocks negative
feedback in visual and spatial reversal learning in the rat: behavioural and
computational evidence.  Psychopharmacology 236, 2307-2323, doi:10.1007/s00213-019-05296-y.

Task: a rat chooses between two levers; the better lever is rewarded on 80 % of trials
and the other on 20 %, and the better lever switches after 8 correct choices in a row.
Every rat was tested once at each quinpirole dose (0, 0.025, 0.1, 0.25 mg/kg), up to
200 trials per test.  Each dose test is one session here, ordered by dose (the order in
which the tests were run is not in the file).  Rows past the last completed trial of a
test are empty and are dropped.
"""

from __future__ import annotations

import os

import pandas as pd

from . import datasets

BETTER_ARM = {1: 1, 4: 0}       # reversal_code -> arm with the higher reward probability


def clean(raw_path, doses=None):
    """Read the raw file and return a validated common table (optionally only some doses)."""
    raw = pd.read_csv(raw_path)
    raw = raw.dropna(subset=["outcome", "choice", "reversal_code"]).copy()
    if doses is not None:
        raw = raw[raw["dose"].isin(doses)]
    raw = raw.sort_values(["id", "dose", "trial_number"], kind="stable")
    better = raw["reversal_code"].astype(int).map(BETTER_ARM)
    if better.isna().any():
        raise ValueError("unknown reversal_code values")
    table = pd.DataFrame({
        "subject": raw["id"].astype(int).map("r{:02d}".format).to_numpy(),
        "session": raw["dose"].map("dose_{:g}".format).to_numpy(),
        "trial": raw["trial_number"].astype(int).to_numpy(),
        "choice": raw["choice"].astype(int).to_numpy(),
        "reward": raw["outcome"].astype(int).to_numpy(),
        "better_arm": better.astype(int).to_numpy(),
    })
    table["better_arm"] = table["better_arm"].astype("Int64")
    optimal = raw["was_the_optimal_side_chosen"].astype(int).to_numpy()
    if not ((table["choice"] == table["better_arm"]).astype(int).to_numpy() == optimal).all():
        raise ValueError("better_arm does not match was_the_optimal_side_chosen")
    return datasets.validate(table)


def build(raw_path, out_path, doses=None):
    """Clean the raw file and write the trial table (gzipped csv) to ``out_path``."""
    table = clean(raw_path, doses)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    table.to_csv(out_path, index=False)
    return table
