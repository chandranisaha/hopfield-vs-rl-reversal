# Do Hopfield Episodic Memories Explain Adaptation in Reversal Learning Better than Incremental RL?

INCM 2026 course project — Chandrani Saha (2024113002) and Inesh Roy (2024112015).

The project compares two ways in which an agent can adapt when the better option
switches without warning:

* **incremental RL** — Q-learning keeps one running value per option (Models 1–2);
* **episodic memory** — a Hopfield associative memory stores individual
  (history → choice, reward) episodes and retrieves the ones that resemble the current
  situation (Model 3), alone or mixed with Q-learning (Model 4).

It has three parts: (i) simulation of the agents on a probabilistic reversal task,
(ii) parameter and model recovery, (iii) fits to real choices of mice from the
International Brain Laboratory (IBL), of 150 humans and of 12 rats on reversal tasks.

* Report: [report/report.pdf](report/report.pdf)
* Slides: [presentation/slides.pdf](presentation/slides.pdf)
  (PowerPoint copy: [presentation/slides.pptx](presentation/slides.pptx))

## Quick start

```bash
python -m venv .venv               # Linux/macOS: python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m pytest tests -q          # 28 tests, a few seconds
python demo.py                     # the whole project in miniature, a few seconds
```

Every number and figure in the report comes from the committed files in `results/`
and `figures/`; the run order below rebuilds them.

## Layout

```
hopfield_rl/            the library
  envs.py               Environment: two-armed bandit with a reversal schedule
  agents.py             Agent interface (choose / update) and all models
  hopfield.py           classical (1982) and modern (2021) Hopfield networks on toy patterns
  simulate.py           running agents; reversal-aligned behavioural measures
  likelihood.py         exact choice likelihood of every model (+ analytic gradients)
  fitting.py            bounded multi-start maximum likelihood, grid over (L, M), cross-validation
  ibl.py                download and cleaning of the IBL mouse data
  datasets.py           common trial table for the human and rat data (checks, reversal points)
  human.py              cleaning of the human data into the common table
  rat.py                cleaning of the rat data into the common table
  experiments.py        simulation / recovery building blocks, parallel map
  plotting.py           shared figure style
scripts/                one script per analysis step (run in order)
tests/test_core.py      unit tests of the models, likelihoods and fitting
tests/test_datasets.py  unit tests of the common trial table
demo.py                 short end-to-end demo
data/                   cleaned IBL trial table and session list (see Data)
data/human/, data/rat/  cleaned trial tables (trials.csv.gz) and SOURCE.md
results/                numbers behind every figure (JSON / NPZ)
results/ibl/, results/human/, results/rat/
                        per-subject fits (one JSON + one NPZ per mouse, person or rat)
figures/                all figures (the PDFs are committed; PNG copies are ignored by git)
report/                 the report (LaTeX source + PDF)
docs/                   project proposal
presentation/           presentation slides (Beamer source, PDF and a PowerPoint copy)
```

The cleaned IBL table `data/ibl_trials.csv.gz` is committed, so running script 4
(the download) is optional.

## Setup

Python 3.10 or newer.

```bash
python -m venv .venv               # Linux/macOS: python3 -m venv .venv
.venv\Scripts\activate            # Windows   (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
```

`requirements.txt` lists numpy, scipy, matplotlib, pandas, pyarrow, ONE-api (only
needed for the IBL download in script 4) and pytest.

## Tests

```bash
python -m pytest tests -q         # 28 tests, about 5 s
```

The 28 tests are 20 in `tests/test_core.py` (environment, agents, Hopfield networks,
exact likelihood and gradients, fitting) and 8 in `tests/test_datasets.py` (the common
trial table of the human and rat data).

## Demo

```bash
python demo.py
```

Runs in about 5 s on a 14-core PC: the four agents play one reversal session, the retrieval
weights of the Hopfield memory are shown for a blurred and a sharp memory, and all four
models are fitted to the Hopfield agent's choices (BIC selects the generating model).
Output: a table in the terminal and `figures/demo.pdf` (plus a PNG copy).

## Reproducing every result

Run the scripts in order from the project root. Each one writes its numbers to
`results/` and its figures to `figures/`. All random seeds are fixed.

| Step | Command | What it does | Time* |
|---|---|---|---|
| 1 | `python scripts/01_sanity_checks.py` | Q-learning converges to the true arm values; classical Hopfield capacity (≈ 0.14 N) and cue noise; modern Hopfield capacity and β | 3 min |
| 2 | `python scripts/02_behaviour.py` | all models on the reversal task over parameter grids; reversal-aligned curves; trials to recover, perseveration, reward rate; classical-memory agent vs. load and cue noise | 15 min |
| 3 | `python scripts/03_recovery.py` | parameter recovery and model recovery (confusion matrix), 100 simulated data sets per model | 60 min |
| 4 | `python scripts/04_download_ibl.py` | downloads the mouse data (see below) | network |
| 5 | `python scripts/05_fit_ibl.py` | fits all models to every mouse; 5-fold cross-validation over sessions; posterior-predictive simulations | about 4 h |
| 6 | `python scripts/06_ibl_figures.py` | model comparison statistics (CV log-likelihood, BIC, sign tests) and figures | 1 min |
| 7 | `python scripts/07_ibl_recovery.py` | model recovery repeated on the mouse task (synthetic mice with known mechanism) | about 45 min |
| 8 | `python scripts/08_fit_dataset.py --dataset rat` | fits all models to every rat; 4-fold cross-validation over doses; posterior-predictive simulations → `results/rat/`, `results/rat_fits.json` | approx. 40 s† |
| 8 | `python scripts/08_fit_dataset.py --dataset human` | the same for every participant; 2-fold cross-validation over test and retest → `results/human/`, `results/human_fits.json` | approx. 4 min† |
| 9 | `python scripts/09_dataset_figures.py --dataset rat` | model comparison statistics and figures → `results/rat_summary.json`, `figures/fig10_rat_*` | approx. 30 s† |
| 9 | `python scripts/09_dataset_figures.py --dataset human` | the same for the humans → `results/human_summary.json`, `figures/fig9_human_*` | approx. 30 s† |
| 10 | `python scripts/10_dataset_recovery.py --dataset rat` | model recovery on the rat task → `results/rat_recovery.json`, `figures/rat_recovery.pdf` | approx. 20 s† |
| 10 | `python scripts/10_dataset_recovery.py --dataset human` | model recovery on the human task → `results/human_recovery.json`, `figures/human_recovery.pdf` | approx. 2 min† |
| 11 | `python scripts/11_cross_dataset_figure.py` | reversal curves of humans and rats with the Q-learning and Hopfield simulations (Fig. 6 of the report) → `figures/fig11_cross_dataset.pdf` | approx. 2 s† |

\* on a 12-thread laptop with 6 worker processes. † on a 14-core PC, also with 6
worker processes. Set the environment variable
`HRL_WORKERS` to change the number of worker processes (each needs about 200 MB of
memory). Scripts 2, 3, 7 and 10 accept `--plot-only` to redraw figures from stored
results; scripts 6, 9 and 11 only read stored fits and are always fast. Scripts 1–3, 5
and 8 accept `--quick` for a fast, low-precision test run; its outputs get a `_quick`
suffix (ignored by git), so the committed results are never overwritten. Scripts 5,
7, 8 and 10 are resumable: finished fits are stored in `results/ibl/parts/`,
`results/ibl_recovery_parts/` and `results/<dataset>/parts/` and skipped when the script
is started again. Keep the computer awake while script 5 runs. Redrawing a figure
rewrites its PDF even when nothing changed (new date stamp and font data), so git may
show committed PDFs as modified after a run.

### Figures in the report

| Report | File | Made by |
|---|---|---|
| Fig. 1 | `figures/fig1_sanity.pdf` | script 1 |
| Fig. 2 | `figures/fig2_behaviour.pdf` | script 2 |
| Fig. 3 | `figures/fig5_model_recovery.pdf` | script 3 |
| Fig. 4 | `figures/fig6_ibl_comparison.pdf` | script 6 |
| Fig. 5 | `figures/fig7_ibl_switch.pdf` | script 6 |
| Fig. 6 | `figures/fig11_cross_dataset.pdf` | script 11 |
| Table I | `results/ibl_summary.json` | script 6 |
| Table II | `results/{ibl,human,rat}_summary.json`, `results/*_recovery*.json` | scripts 6, 7, 9, 10 |

The other figures (`fig3`, `fig4`, `fig8`, `fig9_human_*`, `fig10_rat_*`,
`*_recovery.pdf`, `demo.pdf`) are supplementary and are used in the slides.

## Data

**Simulated task (main data set).** Two arms; the better arm pays with probability 0.8
and the other with 0.2; the better arm switches every 20–40 trials; 1000 trials per
agent. Generated on the fly by `hopfield_rl/envs.py`.

**Real data: IBL mouse behaviour.** `scripts/04_download_ibl.py` downloads behavioural
trial tables of the biased-block task (`biasedChoiceWorld`) from the public IBL
behaviour data release (tag `2021_Q1_IBL_et_al_Behaviour`; The International Brain
Laboratory 2021, eLife 10:e63711) through the
[ONE API](https://int-brain-lab.github.io/ONE/) from
`https://openalyx.internationalbrainlab.org`. No registration is needed for the script
as written: it uses the public read-only credentials documented by the IBL
(user `intbrainlab`, password `international`). The IBL has announced that this shared
account will be retired; if the login fails, create a free account at
<https://openalyx.internationalbrainlab.org/signup> and put its user name and password
in `hopfield_rl/ibl.py` (`connect`).

* Selection (fixed in code before any model was fitted): mice with at least 15
  biased-block sessions in the release; laboratories are visited round-robin in
  alphabetical order, taking their mice alphabetically, until 15 mice are selected; for
  each mouse the 15 most recent biased-block sessions are used.
* Inclusion: a session needs at least 200 completed trials and both biased block
  types; a mouse needs at least 10 such sessions. Trials without a response are dropped.
* Result: 14 mice from 9 laboratories, 208 sessions, 142,219 trials (one of the 15
  selected mice has no trial tables on the server).
* Only the per-session trial tables are downloaded (about 60 kB each, about 15 MB in
  total). They are cached in `data/ibl_cache/`; the selected sessions are listed in
  `data/ibl_sessions.csv`; the cleaned table used by all analyses is
  `data/ibl_trials.csv.gz` (one row per trial: mouse, session, signed contrast, stimulus
  side, choice, reward, block prior, response time). The download is resumable.

The IBL data are released under a CC-BY 4.0 licence.

## Models in one place

On trial *t* the agent chooses *c_t* and receives reward *r_t* ∈ {0, 1}.

| Model | Value signal | Free parameters |
|---|---|---|
| 1 Q-learning | Q(c) ← Q(c) + α (r − Q(c)); P(c = k) ∝ exp(θ Q(k)) | α, θ |
| 2 Q + stickiness | adds κ to the logit of the previously chosen arm | α, θ, κ |
| 3 Hopfield (modern) | key = previous L (choice, reward) pairs, one-hot; w_i = softmax_i(β k_iᵀq) over the last M episodes; V(a) = Σ w_i r_i 1[c_i = a] / (Σ w_i 1[c_i = a] + ε) | β, M, L, θ |
| 3c Hopfield (classical) | binary Hebbian network over (key, choice, reward) patterns, cue with key and candidate action, iterate sign(Wξ), read the reward units | M, L, θ |
| 4 Hybrid | V = (1 − λ) Q + λ V_epi | α, θ, β, M, L, λ |

Fixed constants: Q₀ = 0.5, ε = 10⁻⁶. On the mouse data every model additionally has
one stimulus weight per contrast level and a constant side bias (logistic stimulus
term); "arms" are the left and right choices and the reward is the water reward. The
supplementary models "Hopfield + κ" and "Hybrid + κ" add the stickiness term of Model 2
to Models 3 and 4.

## Model weights

No neural network is trained in this project. The fitted model parameters of every
subject (the model weights of this project) are stored in
`results/<dataset>/<subject>.json` and collected in `results/<dataset>_fits.json`
(`<dataset>` is `ibl`, `human` or `rat`); they include the parameters re-fitted on each
cross-validation fold. The per-trial arrays (held-out log-likelihood, predicted choice
probabilities, posterior-predictive simulations) are in the matching `.npz` files.

## Main results

* **Sanity checks.** Q-values converge to the true arm values (0.790 / 0.191 for 0.8 / 0.2).
  The classical Hopfield network breaks down around 0.14 N stored patterns; the modern
  network (β = 1) retrieves perfectly up to 50 N.
* **Reversal task.** A Hopfield memory with a short window (M = 2) earns as much as the
  best Q-learner (reward rate 0.687 vs. 0.686). Long windows and blurred retrieval
  (low β) cause interference; a sharp memory spanning several blocks adapts fast again.
  The classical-memory agent is limited by interference between similar episodes, not
  by the 0.14 N capacity.
* **Recovery.** BIC identifies the generating model in 92.5 % of 400 simulated data
  sets; parameters of Models 1–3 are recovered with Spearman ρ ≥ 0.92.
* **Mice (14 mice, 142,219 trials, 5-fold CV over sessions).** Plain Q-learning is no
  better than a model without history. The Hopfield model beats it in 14/14 mice, but
  Q + stickiness is the best of the four proposed models (9/14 mice; its lead over
  Hopfield is not significant, sign test p = 0.42). The fitted memory uses M = 2 and
  β = 0 in most mice, i.e. a two-trial outcome average without similarity-based
  retrieval. Adding stickiness to the Hopfield / hybrid model gives the best account
  (better than Q + stickiness in 12/14 and 13/14 mice). The Hopfield model reproduces
  the choice curve after block switches best.
* **Recovery on the mouse task.** Q, Q + stickiness and Hopfield are identified in
  14/14 synthetic mice each; the hybrid is confused with Hopfield (6/14 correct).

## Human and rat data

Two more data sets, both from true probabilistic reversal tasks with no stimulus term,
are cleaned into one common trial table (`hopfield_rl/datasets.py`: columns
`subject, session, trial, choice, reward, better_arm`). Source, licence, citation and
cleaning steps for each are in its `SOURCE.md`.

* **Humans** (`data/human/`): Williams et al. (2025), University of Reading,
  CC-BY 4.0. 150 participants, test and retest, 44,583 trials, 9 reversals per session,
  reward 0.75 / 0.23.
* **Rats** (`data/rat/`): Alsiö et al. (2019), University of Cambridge, CC-BY 4.0.
  12 rats, one session per quinpirole dose (0, 0.025, 0.1, 0.25 mg/kg), 7,759 trials,
  reversal after 8 correct choices in a row, reward 0.79 / 0.20.

The cleaned tables are committed and scripts 8–10 (see the run order above) read them
directly. The raw downloads are not committed on purpose (`data/<dataset>/raw/` is
ignored by git); get them from the DOI given in each `SOURCE.md`. From the human
`Data.zip` only `Data/Raw/RL_Data_Retest_R_wo.txt` is needed, and from the rat
`Alsio 2019 Psychopharm.zip` only `Alsio_2019_quinpirole_PRL.csv`; put each file
directly in `data/human/raw/` or `data/rat/raw/` and rebuild the cleaned tables with
`hopfield_rl/human.py` and `hopfield_rl/rat.py`:

```bash
python -c "from hopfield_rl import human; human.build('data/human/raw/RL_Data_Retest_R_wo.txt', 'data/human/trials.csv.gz')"
python -c "from hopfield_rl import rat; rat.build('data/rat/raw/Alsio_2019_quinpirole_PRL.csv', 'data/rat/trials.csv.gz')"
```

* **Humans (2-fold CV over test and retest).** Q-learning and Q + stickiness win most
  participants (46 and 53 of 150 among the four proposed models; Hopfield 27, hybrid 24).
  Paired, Q-learning predicts held-out choices better than the Hopfield model in 104/150
  participants (sign test p < 10⁻⁵). The Hopfield model has the best mean only because
  of a few participants where it gains a lot. The fitted memory again uses M = 2 with
  β close to 0, a short outcome average.
* **Rats (4-fold CV over doses).** No model is reliably better: Q + stickiness has the
  best mean and wins 5 of 12 rats, and Hopfield vs Q-learning is 6 to 6 (p = 1.0).
  Learning is very fast (median α = 0.90) and the memory uses M = 2.
* **Recovery on these tasks.** Q-learning and Hopfield are identified well (humans
  148/150 and 139/150, rats 12/12 each). The hybrid is mostly mistaken for Q-learning
  (6/150 and 3/12 correct), so these data cannot separate the hybrid from Q-learning.
