"""Unit tests for the common trial table (hopfield_rl/datasets.py): run with  python -m pytest tests -q

Assumptions to check against hopfield_rl/datasets.py:
* validate raises ValueError for every kind of bad table;
* an unknown better_arm is stored as NaN (an empty cell in the csv);
* reversal_points returns positions i in the subject's trial sequence with
  better_arm[i] != better_arm[i - 1], i.e. the first trial of the new block.
"""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from hopfield_rl.likelihood import ChoiceData

COLUMNS = ["subject", "session", "trial", "choice", "reward", "better_arm"]


def _table():
    import pandas as pd
    return pd.DataFrame({
        "subject": ["m1"] * 6,
        "session": ["s1", "s1", "s1", "s2", "s2", "s2"],
        "trial": [0, 1, 2, 0, 1, 2],
        "choice": [0, 1, 1, 0, 0, 1],
        "reward": [1, 0, 1, 1, 0, 0],
        "better_arm": [0, 0, 1, np.nan, 1, 1],
    })


# ---------------------------------------------------------------- validate
def test_validate_accepts_valid_table():
    from hopfield_rl import datasets
    datasets.validate(_table())


def test_validate_rejects_bad_values():
    from hopfield_rl import datasets
    for col, bad in [("choice", 2), ("choice", -1), ("reward", 2), ("reward", np.nan),
                     ("better_arm", 2), ("better_arm", -1)]:
        df = _table()
        if bad is np.nan:
            df[col] = df[col].astype(float)
        df.loc[1, col] = bad
        with pytest.raises(ValueError):
            datasets.validate(df)


def test_validate_rejects_missing_columns():
    from hopfield_rl import datasets
    for col in COLUMNS:
        with pytest.raises(ValueError):
            datasets.validate(_table().drop(columns=col))


def test_validate_rejects_non_increasing_trials():
    from hopfield_rl import datasets
    for trials in ([0, 1, 1, 0, 1, 2], [0, 2, 1, 0, 1, 2]):
        df = _table()
        df["trial"] = trials
        with pytest.raises(ValueError):
            datasets.validate(df)


# ---------------------------------------------------------------- to_choice_data
def test_to_choice_data_session_index_and_arrays():
    from hopfield_rl import datasets
    df = _table()
    data = datasets.to_choice_data(df)
    assert isinstance(data, ChoiceData)
    assert data.X is None
    assert data.choices.tolist() == df.choice.tolist()
    assert data.rewards.tolist() == df.reward.tolist()
    assert np.array_equal(np.unique(data.session), np.arange(df.session.nunique()))
    for label in df.session.unique():
        assert len(set(data.session[(df.session == label).to_numpy()])) == 1
    assert data.session[0] != data.session[-1]


# ---------------------------------------------------------------- reversal_points
def test_reversal_points_within_sessions():
    import pandas as pd
    from hopfield_rl import datasets
    df = pd.DataFrame({
        "subject": ["m1"] * 8,
        "session": ["s1"] * 5 + ["s2"] * 3,
        "trial": [0, 1, 2, 3, 4, 0, 1, 2],
        "choice": [0, 0, 1, 1, 0, 1, 1, 0],
        "reward": [1, 1, 1, 0, 1, 1, 0, 1],
        "better_arm": [0, 0, 1, 1, 0, 1, 1, 0],
    })
    assert np.asarray(datasets.reversal_points(df)).tolist() == [2, 4, 7]


def test_reversal_points_ignore_session_boundary():
    import pandas as pd
    from hopfield_rl import datasets
    df = pd.DataFrame({
        "subject": ["m1"] * 6,
        "session": ["s1"] * 3 + ["s2"] * 3,
        "trial": [0, 1, 2, 0, 1, 2],
        "choice": [0, 0, 0, 1, 1, 1],
        "reward": [1, 1, 1, 1, 1, 1],
        "better_arm": [0, 0, 0, 1, 1, 1],
    })
    assert len(np.asarray(datasets.reversal_points(df))) == 0


# ---------------------------------------------------------------- load_trials
def test_load_trials_round_trips_csv_gz(tmp_path):
    from hopfield_rl import datasets
    df = _table()
    path = tmp_path / "trials.csv.gz"
    df.to_csv(path, index=False)
    out = datasets.load_trials(str(path))
    assert len(out) == len(df)
    for col in ["subject", "session"]:
        assert out[col].astype(str).tolist() == df[col].tolist()
    for col in ["trial", "choice", "reward"]:
        assert out[col].astype(int).tolist() == df[col].tolist()
    assert out.better_arm.isna().tolist() == df.better_arm.isna().tolist()
    known = df.better_arm.notna().to_numpy()
    assert np.array_equal(out.better_arm.astype(float).to_numpy()[known], df.better_arm.to_numpy()[known])
