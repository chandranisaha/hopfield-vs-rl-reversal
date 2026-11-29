"""Model recovery in the regime of a new reversal dataset (human or rat).

Same check as scripts/07_ibl_recovery.py, on the subject's real reversal task: for
every subject, each of the four models - with the parameters fitted to that subject -
performs the task on the subject's own reversal schedule (same sessions, same trials,
same ``better_arm``).  A choice of the better arm is rewarded with the subject's
observed reward rate on the better arm, a choice of the worse arm with the rate on the
worse arm.  All four models are then fitted to each synthetic data set exactly as they
are fitted to the subjects, and the winner is chosen by BIC.  Subjects whose reversal
schedule is not known on every trial are skipped.

Requires: results/<dataset>/*.json (script 08).
Outputs:  results/<dataset>_recovery.json, figures/<dataset>_recovery.*
Usage:    python scripts/10_dataset_recovery.py --dataset {human,rat} [--plot-only]
"""

import json
import os
import sys

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")          # before numpy is imported (also in the workers)

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from hopfield_rl import datasets
from hopfield_rl.agents import make_agent
from hopfield_rl.experiments import DATA, FIGURES, RESULTS, pmap
from hopfield_rl.fitting import fit_model
from hopfield_rl.likelihood import ChoiceData, Likelihood
from hopfield_rl.plotting import INK, SEQ_CMAP, plt, save, set_style

FOUR = ["Q", "QK", "HOP", "HYB"]
NAMES = ["Q", "Q+κ", "Hopfield", "Hybrid"]
L_GRID = (1, 2, 3)
M_GRID = (2, 4, 8, 16, 32, 64, 128)
STARTS = {"Q": 12, "QK": 12, "HOP": 3, "HYB": 1}
DATASET = sys.argv[sys.argv.index("--dataset") + 1] if "--dataset" in sys.argv else None
TABLE = os.path.join(DATA, str(DATASET), "trials.csv.gz")
OUT = os.path.join(RESULTS, f"{DATASET}_recovery.json")
PARTS = os.path.join(RESULTS, str(DATASET), "parts", "recovery")


def recover(task):
    subject, index, gen = task
    part = os.path.join(PARTS, f"{subject}__{gen}.json")
    if os.path.exists(part):                 # resumable: finished tasks are skipped
        with open(part) as f:
            return json.load(f)
    table = datasets.load_trials(TABLE)
    st = table[table.subject == subject].reset_index(drop=True)
    real = datasets.to_choice_data(st)
    with open(os.path.join(RESULTS, DATASET, f"{subject}.json")) as f:
        rec = json.load(f)
    fitted = rec["models"][gen]
    p_better, p_worse = rec["reward_rate_better"], rec["reward_rate_worse"]
    # the fitted model performs the task on the subject's reversal schedule
    rng = np.random.default_rng([99, index, FOUR.index(gen)])
    better = st.better_arm.to_numpy(dtype=np.int64)
    choices = np.empty(real.n_trials, dtype=np.int64)
    rewards = np.empty(real.n_trials, dtype=np.int64)
    agent = make_agent(gen, fitted["params"])
    for sl in real.session_slices():
        agent.reset()
        for t in range(sl.start, sl.stop):
            c = agent.choose(rng)
            r = int(rng.random() < (p_better if c == better[t] else p_worse))
            agent.update(c, r)
            choices[t], rewards[t] = c, r
    lik = Likelihood(ChoiceData(choices, rewards, real.session))
    fits = {}
    for m in FOUR:
        fit = fit_model(lik, m, n_starts=STARTS[m], rng=rng, L_grid=L_GRID, M_grid=M_GRID,
                        hybrid_top_cells=6 if m == "HYB" else None)
        fits[m] = {"params": fit["params"], "nll": fit["nll"], "bic": fit["bic"]}
    out = {"subject": subject, "gen_model": gen, "true": fitted["params"], "fits": fits,
           "accuracy": float(np.mean(choices == better))}
    os.makedirs(PARTS, exist_ok=True)
    with open(part + ".tmp", "w") as f:
        json.dump(out, f)
    os.replace(part + ".tmp", part)
    return out


def summarise(runs):
    C = np.zeros((4, 4))
    for r in runs:
        C[FOUR.index(r["gen_model"]), int(np.argmin([r["fits"][m]["bic"] for m in FOUR]))] += 1
    P = C / C.sum(axis=1, keepdims=True)
    fam = np.array([[C[:2, :2].sum(), C[:2, 2:].sum()], [C[2:, :2].sum(), C[2:, 2:].sum()]])
    return {"models": FOUR, "counts": C.tolist(), "p_fit_given_sim": P.tolist(),
            "accuracy": float(np.trace(C) / C.sum()),
            "family_p_fit_given_sim": (fam / fam.sum(axis=1, keepdims=True)).tolist(),
            "n_per_model": int(C.sum(axis=1)[0])}


def main():
    if DATASET not in ("human", "rat"):
        sys.exit("usage: python scripts/10_dataset_recovery.py --dataset {human,rat} [--plot-only]")
    set_style()
    if "--plot-only" in sys.argv:
        with open(OUT) as f:
            res = json.load(f)
    else:
        table = datasets.load_trials(TABLE)
        subjects = sorted(s for s, g in table.groupby("subject") if g.better_arm.notna().all())
        skipped = sorted(set(table.subject) - set(subjects))
        print(f"{len(subjects)} subjects, {len(skipped)} skipped (unknown schedule)", flush=True)
        # hybrids are the slowest fits: spread them evenly over the workers
        tasks = [(s, i, g) for g in FOUR for i, s in enumerate(subjects)]
        runs = pmap(recover, tasks, desc="synthetic subjects")
        res = {"dataset": DATASET, "skipped_subjects": skipped, **summarise(runs), "runs": runs}
        with open(OUT, "w") as f:
            json.dump(res, f, indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "runs"}, indent=1))

    P = np.array(res["p_fit_given_sim"])
    fig, ax = plt.subplots(figsize=(2.6, 2.3), constrained_layout=True)
    ax.imshow(P, cmap=SEQ_CMAP, vmin=0, vmax=1)
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f"{P[i, j]:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if P[i, j] > 0.55 else INK)
    ax.set_xticks(range(4))
    ax.set_xticklabels(NAMES, fontsize=6.5)
    ax.set_yticks(range(4))
    ax.set_yticklabels(NAMES, fontsize=6.5)
    ax.set(xlabel="best-fitting model (BIC)", ylabel="simulated model",
           title=f"Recovery on the {DATASET} task")
    ax.grid(False)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    save(fig, os.path.join(FIGURES, f"{DATASET}_recovery"))


if __name__ == "__main__":
    main()
