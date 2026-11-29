"""Williams et al. (2025) human probabilistic reversal learning: trial table in the
common format.

Data: Williams, Fitzgibbon & Brady, "Reversal learning reliability dataset", University of
Reading, doi:10.17864/1947.001377, licence CC-BY 4.0.  File
``Data/Raw/RL_Data_Retest_R_wo.txt`` from ``Data.zip``.

Cite: Williams, B., FitzGibbon, L., Brady, D. & Christakou, A. (2025).  Sample size
matters when estimating test-retest reliability of behaviour.  Behavior Research
Methods 57, 123, doi:10.3758/s13428-025-02599-1.

Task: 150 participants chose between two abstract stimuli on 150 trials, twice (test and
retest); the better stimulus changes during the task.  The file has no choice or reward
column, only ``correct`` (better stimulus chosen), ``stay`` (same choice as on the
previous trial) and ``pfb`` (feedback on the previous trial, +1/-1).  Choices are rebuilt
from ``stay`` (the first choice of a session is labelled 0; the labels of the two stimuli
are arbitrary), the better stimulus from ``correct`` and the choice, and the reward of a
trial from ``pfb`` on the next trial.  The last trial of each session has no recorded
outcome and is dropped.  Rows without a participant id are dropped.  The file has no
trial number, so rows are taken in file order.
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

from . import datasets


def _session_table(subject, session, x):
    """Common-format rows of one session (all but the last trial)."""
    stay = x["stay"].to_numpy()
    choice = np.zeros(len(x), dtype=int)
    for t in range(1, len(x)):
        choice[t] = choice[t - 1] if stay[t] == 1 else 1 - choice[t - 1]
    better = np.where(x["correct"].to_numpy() == 1, choice, 1 - choice)
    reward = (x["pfb"].to_numpy()[1:] == 1).astype(int)
    n = len(x) - 1
    return pd.DataFrame({"subject": subject, "session": session, "trial": np.arange(n),
                         "choice": choice[:n], "reward": reward, "better_arm": better[:n]})


def clean(raw_path):
    """Read the raw file and return a validated common table."""
    raw = pd.read_csv(raw_path, encoding="utf-8-sig").dropna(subset=["SubID"])
    parts = [_session_table(f"h{int(s):03d}", f"ses{int(ses)}", x)
             for (s, ses), x in raw.groupby(["SubID", "Session"], sort=True)]
    table = pd.concat(parts, ignore_index=True)
    table["better_arm"] = table["better_arm"].astype("Int64")
    return datasets.validate(table)


def build(raw_path, out_path):
    """Clean the raw file and write the trial table (gzipped csv) to ``out_path``."""
    table = clean(raw_path)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    table.to_csv(out_path, index=False)
    return table
