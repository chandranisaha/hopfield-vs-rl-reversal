"""Model comparison on a second data set (human or rat reversal learning).

  * per-subject held-out log-likelihood of every model, BIC as a check;
  * wins per subject, sign test and Wilcoxon test across subjects for the best model
    and for the pairwise questions of the proposal;
  * observed vs. simulated choice curves aligned to reversals: P(choose the new better
    arm) around every reversal, where each fitted model performs the task on the
    subject's own reversal schedule.

Requires: results/<dataset>/*.json (script 08), data/<dataset>/trials.csv.gz.
Outputs:  results/<dataset>_summary.json,
          figures/fig9_human_comparison.*, figures/fig9_human_reversal.*   (human)
          figures/fig10_rat_comparison.*, figures/fig10_rat_reversal.*     (rat)
Usage:    python scripts/09_dataset_figures.py --dataset {human,rat}
"""

import glob
import json
import os
import sys

import numpy as np
from scipy.stats import binomtest, wilcoxon

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from hopfield_rl.agents import make_agent
from hopfield_rl.experiments import DATA, FIGURES, RESULTS, pmap
from hopfield_rl.likelihood import LABELS
from hopfield_rl.plotting import (DATA_COLOR, INK2, MODEL_COLORS, MUTED, panel_label, plt, save,
                                  set_style)

DATASETS = {"human": ("fig9", "participants"), "rat": ("fig10", "rats")}
ALL = ["Q", "QK", "HOP", "HYB", "HOPC", "HOPK", "HYBK"]
FOUR = ["Q", "QK", "HOP", "HYB"]                 # the four models of the proposal
EXTRA = ["HOPC", "HOPK", "HYBK"]
PAIRS = [("HOP", "Q"), ("HOP", "QK"), ("HYB", "Q"), ("HYB", "QK"), ("HYB", "HOP"),
         ("QK", "Q"), ("HYBK", "QK"), ("HOPK", "QK"), ("HYBK", "HYB"), ("HOPC", "HOP")]
PRE, POST = 10, 30
N_SIM = 10
SHORT = {"Q": "Q", "QK": "Q+κ", "HOP": "Hopfield", "HYB": "Hybrid",
         "HOPC": "Classical", "HOPK": "Hopfield+κ", "HYBK": "Hybrid+κ"}


def dataset_arg():
    """Value of --dataset (human or rat)."""
    if "--dataset" not in sys.argv or sys.argv.index("--dataset") + 1 >= len(sys.argv):
        sys.exit("usage: python scripts/09_dataset_figures.py --dataset {human,rat}")
    name = sys.argv[sys.argv.index("--dataset") + 1]
    if name not in DATASETS:
        sys.exit(f"--dataset must be one of {sorted(DATASETS)}, got {name!r}")
    return name


def load_results(results_dir):
    """Fit records of every subject (one json per subject, written by script 08)."""
    subjects = []
    for path in sorted(glob.glob(os.path.join(results_dir, "*.json"))):
        with open(path) as f:
            subjects.append(json.load(f))
    if not subjects:
        sys.exit(f"no fit results in {results_dir}")
    return subjects


def subject_trials(dataset, subjects):
    """Trial arrays of every subject; the only code that depends on hopfield_rl.datasets."""
    from hopfield_rl.datasets import load_trials, reversal_points
    table = load_trials(os.path.join(DATA, dataset, "trials.csv.gz"))
    out = {}
    for s in subjects:
        t = table[table.subject.astype(str) == s["subject"]]
        t = t.sort_values(["session", "trial"]).reset_index(drop=True)
        assert len(t) == s["n_trials"], s["subject"]
        sess = t.session.to_numpy()
        out[s["subject"]] = {
            "session": np.concatenate([[0], np.cumsum(sess[1:] != sess[:-1])]).astype(np.int64),
            "choice": t.choice.to_numpy().astype(np.int64),
            "reward": t.reward.to_numpy().astype(np.int64),
            "better_arm": t.better_arm.to_numpy().astype(np.int64),
            "reversals": np.asarray(reversal_points(t), dtype=np.int64)}
    return out


def sign_test(a, b):
    """Two-sided sign test of a > b across subjects (ties dropped)."""
    wins, losses = int(np.sum(a > b)), int(np.sum(a < b))
    p = binomtest(wins, wins + losses, 0.5).pvalue if wins + losses else 1.0
    return wins, losses, float(p)


def wilcoxon_p(d):
    """Two-sided Wilcoxon signed-rank p-value of the paired differences d."""
    return float(wilcoxon(d).pvalue) if np.any(d != 0) else 1.0


def summarise(subjects, models):
    """Mean held-out log-likelihood, wins per subject and paired tests across subjects."""
    n = len(subjects)
    names = [s["subject"] for s in subjects]
    cv = {m: np.array([s["models"][m]["cv_ll_per_trial"] for s in subjects]) for m in models}
    cv_tot = {m: np.array([s["models"][m]["cv_ll"] for s in subjects]) for m in models}
    bic = {m: np.array([s["models"][m]["bic"] for s in subjects]) for m in models}
    ntr = np.array([s["n_trials"] for s in subjects])
    summary = {"n_subjects": n, "n_trials_total": int(ntr.sum()),
               "n_sessions_total": int(sum(s["n_sessions"] for s in subjects)),
               "subjects": [{"subject": s["subject"], "n_trials": s["n_trials"],
                             "n_sessions": s["n_sessions"]} for s in subjects],
               "models": {}}
    for m in models:
        summary["models"][m] = {
            "label": LABELS[m],
            "mean_cv_ll_per_trial": float(cv[m].mean()),
            "sem_cv_ll_per_trial": float(cv[m].std(ddof=1) / np.sqrt(n)) if n > 1 else 0.0,
            "mean_choice_probability": float(np.exp(cv[m]).mean()),
            "mean_delta_vs_Q_per_1000_trials": float(1000 * (cv[m] - cv["Q"]).mean()),
            "sem_delta_vs_Q_per_1000_trials":
                float(1000 * (cv[m] - cv["Q"]).std(ddof=1) / np.sqrt(n)) if n > 1 else 0.0,
            "sum_cv_ll": float(cv_tot[m].sum()), "sum_bic": float(bic[m].sum()),
            "k": subjects[0]["models"][m]["k"],
        }

    def compare(group, name):
        best_cv = [group[int(np.argmax([cv[m][i] for m in group]))] for i in range(n)]
        best_bic = [group[int(np.argmin([bic[m][i] for m in group]))] for i in range(n)]
        winner = max(group, key=lambda m: cv[m].mean())
        tests = {}
        for m in group:
            if m == winner:
                continue
            wins, losses, p = sign_test(cv[winner], cv[m])
            d = cv[winner] - cv[m]
            tests[m] = {"subjects_winner_better": wins, "subjects_other_better": losses,
                        "sign_test_p": p, "wilcoxon_p": wilcoxon_p(d),
                        "mean_delta_ll_per_1000_trials": float(1000 * d.mean()),
                        "mean_delta_ll_total_per_subject": float((cv_tot[winner] - cv_tot[m]).mean())}
        summary[name] = {"models": group, "best_by_mean_cv": winner,
                         "subjects_won_cv": {m: best_cv.count(m) for m in group},
                         "subjects_won_bic": {m: best_bic.count(m) for m in group},
                         "best_by_summed_bic": min(group, key=lambda m: bic[m].sum()),
                         "winner_vs_others": tests,
                         "per_subject_best_cv": dict(zip(names, best_cv)),
                         "per_subject_best_bic": dict(zip(names, best_bic))}

    compare([m for m in FOUR if m in models], "four_models")
    compare(models, "all_models")
    summary["pairwise"] = {}
    for a, b in PAIRS:
        if a in cv and b in cv:
            wins, losses, p = sign_test(cv[a], cv[b])
            summary["pairwise"][f"{a}_vs_{b}"] = {
                "subjects_first_better": wins, "subjects_second_better": losses,
                "sign_test_p": p, "wilcoxon_p": wilcoxon_p(cv[a] - cv[b]),
                "mean_delta_ll_per_1000_trials": float(1000 * (cv[a] - cv[b]).mean())}
    summary["parameters"] = {}
    for m in models:
        summary["parameters"][m] = {
            p: {"median": float(np.median([s["models"][m]["params"][p] for s in subjects])),
                "q25": float(np.percentile([s["models"][m]["params"][p] for s in subjects], 25)),
                "q75": float(np.percentile([s["models"][m]["params"][p] for s in subjects], 75)),
                "values": [s["models"][m]["params"][p] for s in subjects]}
            for p in subjects[0]["models"][m]["params"]}
    return summary, cv


def reward_probs(tr):
    """Empirical reward probability of the better and of the worse arm."""
    good = tr["choice"] == tr["better_arm"]
    p_high = float(tr["reward"][good].mean())
    p_low = float(tr["reward"][~good].mean()) if np.any(~good) else 1.0 - p_high
    return p_high, p_low


def simulate(task):
    """Mean simulated P(choose arm 1) per trial when a fitted model performs the task on
    the subject's reversal schedule."""
    model, params, tr, n_rep, seed = task
    rng = np.random.default_rng(seed)
    p_high, p_low = reward_probs(tr)
    better, sess = tr["better_arm"], tr["session"]
    starts = np.concatenate([[0], np.nonzero(np.diff(sess) != 0)[0] + 1, [len(sess)]])
    total = np.zeros(len(sess))
    agent = make_agent(model, params)
    for _ in range(n_rep):
        for a, b in zip(starts[:-1], starts[1:]):
            agent.reset()
            for t in range(a, b):
                c = agent.choose(rng)
                r = int(rng.random() < (p_high if c == better[t] else p_low))
                agent.update(c, r)
                total[t] += c
    return total / n_rep


def aligned(p_arm1, tr):
    """Mean P(choose the new better arm) at every offset from the reversals of one
    subject, staying inside the session, the previous block and the new block."""
    rev, better, sess = tr["reversals"], tr["better_arm"], tr["session"]
    offsets = np.arange(-PRE, POST)
    acc = np.full((len(rev), len(offsets)), np.nan)
    bounds = np.concatenate([[0], rev, [len(p_arm1)]])
    for i, t0 in enumerate(rev):
        lo, hi = bounds[i], bounds[i + 2]
        for j, d in enumerate(offsets):
            k = t0 + d
            if lo <= k < hi and sess[k] == sess[t0]:
                acc[i, j] = p_arm1[k] if better[t0] == 1 else 1.0 - p_arm1[k]
    with np.errstate(invalid="ignore"):
        return offsets, np.nanmean(acc, axis=0)


def reversal_curves(subjects, trials, models):
    """Reversal-aligned curves of the data and of every simulated model, one row per subject."""
    tasks = [(m, s["models"][m]["params"], trials[s["subject"]], N_SIM, [9, i, ALL.index(m)])
             for i, s in enumerate(subjects) for m in models]
    sims = pmap(simulate, tasks, desc="simulations")
    curves = {"data": [], **{f"sim_{m}": [] for m in models}}
    for i, s in enumerate(subjects):
        tr = trials[s["subject"]]
        offsets, c = aligned(tr["choice"].astype(float), tr)
        curves["data"].append(c)
        for j, m in enumerate(models):
            curves[f"sim_{m}"].append(aligned(sims[i * len(models) + j], tr)[1])
    return offsets, {k: np.array(v) for k, v in curves.items()}


def main():
    if hasattr(sys.stdout, "reconfigure"):          # Greek letters on a Windows console
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    dataset = dataset_arg()
    fig_id, who = DATASETS[dataset]
    set_style()
    subjects = load_results(os.path.join(RESULTS, dataset))
    models = [m for m in ALL if m in subjects[0]["models"]]
    n = len(subjects)

    # ---------------------------------------------------------------- statistics
    summary, cv = summarise(subjects, models)
    trials = subject_trials(dataset, subjects)
    for rec in summary["subjects"]:
        tr = trials[rec["subject"]]
        rec["accuracy"] = float(np.mean(tr["choice"] == tr["better_arm"]))
        rec["reward_rate"] = float(tr["reward"].mean())
        rec["n_reversals"] = int(len(tr["reversals"]))
        rec["p_reward_better"], rec["p_reward_worse"] = reward_probs(tr)

    # ---------------------------------------------------------------- reversal-aligned curves
    offsets, curves = reversal_curves(subjects, trials, models)
    d_mean = np.nanmean(curves["data"], axis=0)
    d_sem = np.nanstd(curves["data"], axis=0, ddof=1) / np.sqrt(n)
    post = offsets >= 0
    summary["reversal_curves"] = {"offsets": offsets.tolist(), "n_simulations": N_SIM,
                                  "data_mean": d_mean.tolist(), "rmse_simulation": {}}
    for m in models:
        sim_mean = np.nanmean(curves[f"sim_{m}"], axis=0)
        summary["reversal_curves"]["rmse_simulation"][m] = float(
            np.sqrt(np.nanmean((sim_mean - d_mean)[post] ** 2)))
        summary["reversal_curves"][f"sim_mean_{m}"] = sim_mean.tolist()
    with open(os.path.join(RESULTS, f"{dataset}_summary.json"), "w") as f:
        json.dump(summary, f, indent=1)

    # ---------------------------------------------------------------- comparison figure
    n_folds = len(subjects[0]["models"]["Q"]["cv_ll_by_fold"])
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.3), constrained_layout=True,
                             gridspec_kw={"width_ratios": [1.35, 0.9, 0.9]})
    rng = np.random.default_rng(0)
    ax = axes[0]                          # held-out log-likelihood gain over Q-learning
    show = [m for m in models if m != "Q"]
    for j, m in enumerate(show):
        gain = 1000 * (cv[m] - cv["Q"])
        ax.scatter(j + rng.uniform(-0.16, 0.16, n), gain, s=7, color=MODEL_COLORS[m], alpha=0.55, lw=0)
        ax.errorbar(j, gain.mean(), yerr=gain.std(ddof=1) / np.sqrt(n), fmt="_", color=DATA_COLOR,
                    ms=11, mew=1.4, elinewidth=1.0, capsize=0)
    if any(m in EXTRA for m in show):
        ax.axvline(len([m for m in show if m in FOUR]) - 0.5, color=MUTED, lw=0.6, ls=":")
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.set_xticks(range(len(show)))
    ax.set_xticklabels([SHORT[m] for m in show], fontsize=5.8, rotation=30, ha="right")
    ax.set(ylabel="held-out log-lik. gain over\nQ-learning (nats / 1000 trials)",
           title=f"{n_folds}-fold CV")
    panel_label(ax, "A")

    ax = axes[1]                          # paired differences to Q + kappa
    ref = "QK"
    others = [m for m in FOUR if m != ref]
    for j, m in enumerate(others):
        d = 1000 * (cv[m] - cv[ref])
        ax.scatter(j + rng.uniform(-0.15, 0.15, n), d, s=7, color=MODEL_COLORS[m], alpha=0.55, lw=0)
        ax.errorbar(j, d.mean(), yerr=d.std(ddof=1) / np.sqrt(n), fmt="_", color=DATA_COLOR, ms=11,
                    mew=1.4, elinewidth=1.0)
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.set_xticks(range(len(others)))
    ax.set_xticklabels([SHORT[m] for m in others], fontsize=5.8, rotation=30, ha="right")
    ax.set(ylabel="Δ held-out log-lik. vs. Q+κ\n(nats / 1000 trials)", title="Paired")
    panel_label(ax, "B")

    ax = axes[2]                          # subjects won
    won_cv = summary["four_models"]["subjects_won_cv"]
    won_bic = summary["four_models"]["subjects_won_bic"]
    x = np.arange(len(FOUR))
    ax.bar(x - 0.2, [won_cv[m] for m in FOUR], width=0.36, color=[MODEL_COLORS[m] for m in FOUR])
    ax.bar(x + 0.2, [won_bic[m] for m in FOUR], width=0.36, color=[MODEL_COLORS[m] for m in FOUR],
           alpha=0.45)
    for xi, m in zip(x, FOUR):
        ax.text(xi - 0.2, won_cv[m] + 0.02 * n, str(won_cv[m]), ha="center", fontsize=6, color=INK2)
        ax.text(xi + 0.2, won_bic[m] + 0.02 * n, str(won_bic[m]), ha="center", fontsize=6, color=INK2)
    ax.set_xticks(x)
    ax.set_xticklabels([SHORT[m] for m in FOUR], fontsize=5.8, rotation=30, ha="right")
    ax.set(ylabel=f"{who} best fit", title="Winner", ylim=(0, 1.15 * n + 1))
    ax.text(0.98, 0.97, "solid: CV   pale: BIC", transform=ax.transAxes, ha="right", va="top",
            fontsize=6, color=INK2)
    panel_label(ax, "C")
    save(fig, os.path.join(FIGURES, f"{fig_id}_{dataset}_comparison"))

    # ---------------------------------------------------------------- reversal figure
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.3), constrained_layout=True)
    for ax, group, title in [(axes[0], FOUR, "Simulated models"),
                             (axes[1], EXTRA, "Supplementary models")]:
        ax.fill_between(offsets, d_mean - d_sem, d_mean + d_sem, color=DATA_COLOR, alpha=0.15, lw=0)
        ax.plot(offsets, d_mean, color=DATA_COLOR, lw=1.4, label=who)
        for m in group:
            if m in models:
                ax.plot(offsets, np.nanmean(curves[f"sim_{m}"], axis=0), color=MODEL_COLORS[m],
                        lw=1.1, label=SHORT[m])
        ax.axvline(-0.5, color=MUTED, lw=0.8, ls=":")
        ax.axhline(0.5, color=MUTED, lw=0.5)
        ax.set(xlabel="trials from reversal", title=title, xlim=(-PRE, POST - 1), ylim=(0, 1))
        ax.legend(fontsize=5.5, loc="lower right")
    axes[0].set_ylabel("P(choose new better arm)")
    panel_label(axes[0], "A")
    panel_label(axes[1], "B")
    ax = axes[2]
    for m in models:
        ax.plot(offsets, np.nanmean(curves[f"sim_{m}"], axis=0) - d_mean, color=MODEL_COLORS[m],
                lw=1.1, label=SHORT[m])
    ax.fill_between(offsets, -d_sem, d_sem, color=DATA_COLOR, alpha=0.15, lw=0)
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.axvline(-0.5, color=MUTED, lw=0.8, ls=":")
    ax.set(xlabel="trials from reversal", ylabel=f"simulated model − {who}",
           title="Residuals", xlim=(-PRE, POST - 1))
    panel_label(ax, "C")
    save(fig, os.path.join(FIGURES, f"{fig_id}_{dataset}_reversal"))

    # ---------------------------------------------------------------- console report
    print(f"{dataset}: {n} {who}, {summary['n_trials_total']} trials")
    for m in models:
        v = summary["models"][m]
        print(f"  {LABELS[m]:24s} CV LL/trial {v['mean_cv_ll_per_trial']:.4f}  "
              f"Δ vs Q {v['mean_delta_vs_Q_per_1000_trials']:+7.2f} ± "
              f"{v['sem_delta_vs_Q_per_1000_trials']:.2f} /1000 trials   sum BIC {v['sum_bic']:.0f}")
    for key in ("four_models", "all_models"):
        v = summary[key]
        print(f"\n{key}: best = {v['best_by_mean_cv']}; {who} won (CV) {v['subjects_won_cv']}; "
              f"(BIC) {v['subjects_won_bic']}")
        for m, t in v["winner_vs_others"].items():
            print(f"   vs {m:5s}: {t['subjects_winner_better']}/{n} {who}, sign test p = "
                  f"{t['sign_test_p']:.4g}, Wilcoxon p = {t['wilcoxon_p']:.4g}, "
                  f"Δ = {t['mean_delta_ll_per_1000_trials']:.2f} nats/1000 trials")
    print("\npairwise:", json.dumps(summary["pairwise"], indent=1))
    print("\nreversal-curve RMSE (simulation):", summary["reversal_curves"]["rmse_simulation"])
    for m in models:
        print(m, {p: (round(v["median"], 3), round(v["q25"], 3), round(v["q75"], 3))
                  for p, v in summary["parameters"][m].items()})


if __name__ == "__main__":
    main()
