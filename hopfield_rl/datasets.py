"""Common trial table for the new reversal datasets (human, rat).

Every dataset is cleaned into one long table with a row per trial:

    subject     subject identifier (any string)
    session     session identifier within the subject (any value; the rows of a session
                are contiguous and sessions appear in the order they were run)
    trial       trial number within the session, strictly increasing
    choice      0/1, the arm chosen
    reward      0/1, whether the choice was rewarded
    better_arm  0/1, the arm with the higher reward probability on that trial,
                empty if unknown

Unlike the IBL task there is no stimulus, so ``to_choice_data`` returns a
``ChoiceData`` with ``X=None`` and every model is fitted on the history term alone.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .likelihood import ChoiceData

COLUMNS = ("subject", "session", "trial", "choice", "reward", "better_arm")


def load_trials(path):
    """Read and validate a trial table (csv, optionally gzipped)."""
    df = pd.read_csv(path, dtype={"subject": str})
    df["better_arm"] = df["better_arm"].astype("Int64")
    return validate(df)


def validate(df):
    """Check the table format; raise ``ValueError`` on the first problem found.

    Returns the table unchanged so the call can be chained.
    """
    missing = [c for c in COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"missing columns: {missing}")
    for col in ("subject", "session", "trial", "choice", "reward"):
        if df[col].isna().any():
            raise ValueError(f"empty values in column '{col}'")
    for col in ("choice", "reward"):
        if not df[col].isin((0, 1)).all():
            raise ValueError(f"column '{col}' must be 0/1")
    known = df["better_arm"].dropna()
    if not known.isin((0, 1)).all():
        raise ValueError("column 'better_arm' must be 0/1 or empty")
    for subject, g in df.groupby("subject", sort=False):
        ses = g["session"].to_numpy()
        changes = np.concatenate([[True], ses[1:] != ses[:-1]])
        if len(np.unique(ses)) != changes.sum():
            raise ValueError(f"subject {subject}: rows of a session are not contiguous")
        for session, s in g.groupby("session", sort=False):
            if np.any(np.diff(s["trial"].to_numpy()) <= 0):
                raise ValueError(f"subject {subject}, session {session}: "
                                 "trial numbers are not strictly increasing")
    return df


def to_choice_data(subject_df):
    """ChoiceData for one subject, with sessions numbered 0, 1, ... in table order."""
    if subject_df["subject"].nunique() != 1:
        raise ValueError("table must contain exactly one subject")
    session = pd.factorize(subject_df["session"])[0]
    return ChoiceData(subject_df["choice"].to_numpy(), subject_df["reward"].to_numpy(),
                      session, X=None)


def reversal_points(subject_df):
    """Positions (0-based rows of the subject table, as in its ChoiceData) of the first
    trial after a change of ``better_arm`` within a session.  Changes from or to an
    unknown ``better_arm`` and changes across a session boundary are not counted."""
    b = subject_df["better_arm"].astype("Int64").to_numpy(dtype=float, na_value=np.nan)
    s = pd.factorize(subject_df["session"])[0]
    change = (b[1:] != b[:-1]) & ~np.isnan(b[1:]) & ~np.isnan(b[:-1]) & (s[1:] == s[:-1])
    return np.nonzero(change)[0] + 1
