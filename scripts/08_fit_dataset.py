"""Fit all models to a new reversal dataset (human or rat) and cross-validate.

Same pipeline as scripts/05_fit_ibl.py, on the common trial table of
``hopfield_rl.datasets`` (no stimulus term).  For every subject and every model:
  * maximum-likelihood fit on all trials (parameters, NLL, BIC as a check);
  * 5-fold cross-validation: folds over SESSIONS (one fold per session if a subject has
    fewer than 5); a subject with a single session is split into 5 blocks of
    consecutive trials instead.  All parameters, including the
    discrete L and M, are re-fitted on the training folds, and the log-likelihood of the
    held-out trials is recorded trial by trial;
  * a posterior-predictive simulation: the fitted model plays the subject's own reversal
    schedule (``better_arm``).  The reward probabilities of the better and the worse arm
    are the subject's observed reward rates on those arms.  Skipped (NaN) if the
    schedule is unknown.

Outputs: results/<dataset>/<subject>.json|npz and results/<dataset>_fits.json
Usage:   python scripts/08_fit_dataset.py --dataset {human,rat} [--quick]
                                          [--subjects N] [--table csv --tag name]
"""

import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from hopfield_rl import datasets
from hopfield_rl.agents import make_agent
from hopfield_rl.experiments import DATA, RESULTS, pmap
from hopfield_rl.fitting import cross_validate, fit_model, session_folds
from hopfield_rl.likelihood import MODELS, Likelihood

QUICK = "--quick" in sys.argv
DATASET = sys.argv[sys.argv.index("--dataset") + 1] if "--dataset" in sys.argv else None
MAIN_MODELS = ["Q", "QK", "HOP", "HYB"]              # the four models
EXTRA_MODELS = ["HOPC", "HOPK", "HYBK"]               # classical variant, stickiness controls
ALL_MODELS = MAIN_MODELS + EXTRA_MODELS
L_GRID = (1, 2, 3)
M_GRID = (2, 4, 8, 16, 32, 64, 128)
HYBRID_TOP_CELLS = 6      # hybrids: only the 6 cells preferred by the nested episodic model
N_FOLDS = 5
N_SIM = 10
# random starts: (full-data fit, each CV fold); per (L, M) cell for the episodic models.
# The hybrids additionally start from the optima of their nested models in every cell.
STARTS = {"Q": (12, 8), "QK": (12, 8), "HOP": (3, 2), "HOPK": (3, 2),
          "HOPC": (3, 2), "HYB": (1, 0), "HYBK": (1, 0)}
# optional: --table <csv> --tag <name> run the identical pipeline on another trial table
TABLE = (sys.argv[sys.argv.index("--table") + 1] if "--table" in sys.argv
         else os.path.join(DATA, str(DATASET), "trials.csv.gz"))
TAG = sys.argv[sys.argv.index("--tag") + 1] if "--tag" in sys.argv else DATASET
OUT_DIR = os.path.join(RESULTS, str(TAG) + ("_quick" if QUICK else ""))


def reward_rates(st):
    """Observed reward rate on the better and on the worse arm (NaN if unknown)."""
    known = st.better_arm.notna().to_numpy()
    if not known.any():
        return np.nan, np.nan
    k = st[known]
    on_better = (k.choice == k.better_arm).to_numpy()
    rew = k.reward.to_numpy()
    p_b = rew[on_better].mean() if on_better.any() else np.nan
    p_w = rew[~on_better].mean() if (~on_better).any() else np.nan
    return float(p_b), float(p_w)


def simulate_on_schedule(model, params, data, better_arm, p_better, p_worse, n_rep, seed):
    """Mean simulated P(choose arm 1) per trial when the fitted model performs the task
    itself on the subject's reversal schedule."""
    if np.isnan(p_better) or np.isnan(p_worse) or np.isnan(better_arm).any():
        return np.full(data.n_trials, np.nan)
    rng = np.random.default_rng(seed)
    total = np.zeros(data.n_trials)
    agent = make_agent(model, params)
    for _ in range(n_rep):
        for sl in data.session_slices():
            agent.reset()
            for t in range(sl.start, sl.stop):
                c = agent.choose(rng)
                p = p_better if c == better_arm[t] else p_worse
                agent.update(c, int(rng.random() < p))
                total[t] += c
    return total / n_rep


def subject_folds(data, index):
    """Folds of a subject (identical for every model): whole sessions if there are
    several, otherwise 5 blocks of consecutive trials."""
    if len(np.unique(data.session)) > 1:
        return session_folds(data.session, N_FOLDS, np.random.default_rng([2026, index]))
    return np.arange(data.n_trials) * N_FOLDS // data.n_trials


def fit_one(task):
    """Fit one model to one subject (full data + cross-validation + simulation)."""
    subject, index, model, quick, table_path, out_dir = task
    out = os.path.join(out_dir, "parts", f"{subject}__{model}")
    if os.path.exists(out + ".json"):                 # finished earlier: resume
        return out
    t_start = time.time()
    table = datasets.load_trials(table_path)
    st = table[table.subject == subject].reset_index(drop=True)
    data = datasets.to_choice_data(st)
    lik = Likelihood(data)
    folds = subject_folds(data, index)
    n_folds = len(np.unique(folds))
    rng = np.random.default_rng([2027, index, ALL_MODELS.index(model)])
    grid = dict(L_grid=(1, 2), M_grid=(2, 8, 32)) if quick else dict(L_grid=L_GRID, M_grid=M_GRID)
    if model in ("HYB", "HYBK"):
        grid["hybrid_top_cells"] = HYBRID_TOP_CELLS
    n_full, n_cv = STARTS[model]
    if quick:
        n_full, n_cv = min(n_full, 3), min(n_cv, 2)
    full = fit_model(lik, model, n_starts=n_full, rng=rng, **grid)
    ll, p1, fold_fits = cross_validate(lik, model, folds, n_starts=n_cv, rng=rng, **grid)
    p_b, p_w = reward_rates(st)
    better = st.better_arm.to_numpy(dtype=float, na_value=np.nan)
    sim = simulate_on_schedule(model, full["params"], data, better, p_b, p_w,
                               2 if quick else N_SIM, seed=[7, index, ALL_MODELS.index(model)])
    summary = {
        "params": full["params"],
        "nll": full["nll"], "bic": full["bic"], "aic": full["aic"], "k": full["k"],
        "start_spread": float(np.max(full["start_nlls"]) - np.min(full["start_nlls"])),
        "profile": {f"{L},{M}": v for (L, M), v in full["profile"].items()},
        "cv_ll": float(ll.sum()), "cv_ll_per_trial": float(ll.mean()),
        "cv_ll_by_fold": [float(ll[folds == f].sum()) for f in range(n_folds)],
        "fold_params": [f["params"] for f in fold_fits],
        "minutes": (time.time() - t_start) / 60,
    }
    os.makedirs(os.path.dirname(out), exist_ok=True)
    np.savez_compressed(out + ".npz", cv_ll=ll, cv_p=p1, sim=sim, folds=folds)
    with open(out + ".json", "w") as f:
        json.dump(summary, f, indent=1)
    return out


def main():
    if DATASET not in ("human", "rat") and "--table" not in sys.argv:
        sys.exit("usage: python scripts/08_fit_dataset.py --dataset {human,rat} [--quick]")
    table = datasets.load_trials(TABLE)
    subjects = sorted(table.subject.unique())
    if "--subjects" in sys.argv:
        subjects = subjects[:int(sys.argv[sys.argv.index("--subjects") + 1])]
    models = MAIN_MODELS if QUICK else ALL_MODELS
    print(f"fitting {len(models)} models to {len(subjects)} subjects ({len(table)} trials)", flush=True)
    # slowest models first so that the workers stay balanced
    order = sorted(models, key=lambda m: -(len(MODELS[m][0]) + 10 * MODELS[m][1]))
    tasks = [(s, i, m, QUICK, TABLE, OUT_DIR) for m in order for i, s in enumerate(subjects)]
    pmap(fit_one, tasks, desc="fits")

    # merge the per-model parts into one record (+ one array file) per subject
    res = []
    for s in subjects:
        st = table[table.subject == s].reset_index(drop=True)
        p_b, p_w = reward_rates(st)
        rec = {"subject": s, "n_trials": int(len(st)), "n_sessions": int(st.session.nunique()),
               "n_reversals": int(len(datasets.reversal_points(st))),
               "reward_rate_better": p_b, "reward_rate_worse": p_w, "models": {}}
        arrays = {}
        for m in models:
            part = os.path.join(OUT_DIR, "parts", f"{s}__{m}")
            with open(part + ".json") as f:
                rec["models"][m] = json.load(f)
            npz = np.load(part + ".npz")
            arrays["folds"] = npz["folds"]
            arrays[f"cv_ll_{m}"], arrays[f"cv_p_{m}"], arrays[f"sim_{m}"] = npz["cv_ll"], npz["cv_p"], npz["sim"]
        np.savez_compressed(os.path.join(OUT_DIR, f"{s}.npz"), **arrays)
        with open(os.path.join(OUT_DIR, f"{s}.json"), "w") as f:
            json.dump(rec, f, indent=1)
        res.append(rec)
    with open(os.path.join(RESULTS, f"{TAG}_fits_quick.json" if QUICK else f"{TAG}_fits.json"), "w") as f:
        json.dump(res, f, indent=1)
    for r in res:
        row = "  ".join(f"{m}:{v['cv_ll_per_trial']:.4f}" for m, v in r["models"].items())
        mins = sum(v["minutes"] for v in r["models"].values())
        print(f"{r['subject']:14s} n={r['n_trials']:6d}  {row}  ({mins:.1f} cpu-min)")


if __name__ == "__main__":
    main()
