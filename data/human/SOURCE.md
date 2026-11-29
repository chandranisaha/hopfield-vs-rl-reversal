# Human reversal data

**Source.** Williams, Fitzgibbon & Brady, "Reversal learning reliability dataset", University of Reading. doi:[10.17864/1947.001377](https://doi.org/10.17864/1947.001377), https://researchdata.reading.ac.uk/id/eprint/1377. We use `Data/Raw/RL_Data_Retest_R_wo.txt` (0.9 MB) from `Data.zip`. The rest of the zip is simulation output from the paper and is not needed.

**Licence.** CC-BY 4.0.

**Paper to cite.** Williams, B., FitzGibbon, L., Brady, D. & Christakou, A. (2025). Sample size matters when estimating test–retest reliability of behaviour. *Behavior Research Methods* 57, 123. doi:10.3758/s13428-025-02599-1.

**Task.** 150 participants chose between two abstract stimuli on 150 trials, and did the task twice (test and retest). The better stimulus changes during the task: every session in the file has 9 reversals.

**Columns used.** The file has `SubID, Session, correct, stay, pfb, persev, RT` and no choice or reward column, so both are rebuilt:
- choice: from `stay` (same choice as on the previous trial). The first choice of a session is labelled 0. Which stimulus is called 0 or 1 is arbitrary, which does not matter to the models.
- better_arm: the choice if `correct` is 1, otherwise the other stimulus.
- reward: `pfb` (feedback on the previous trial, +1 or −1) read from the next trial.
- subject: `h001`–`h150`. session: `ses1` (test), `ses2` (retest). trial: row order within the session, since the file has no trial number.

**Cleaning.** The raw file has 44,886 rows. 3 rows have no participant id and were dropped. The last trial of every session has no recorded outcome (there is no next trial to read `pfb` from), so it was dropped: 300 rows. 75 of the 300 sessions have fewer than 150 rows (144 at least). Where the missing trials were is not recorded, so the remaining rows are used in file order.

**After cleaning** (`data/human/trials.csv.gz`, built by `hopfield_rl/human.py`): 150 participants, 300 sessions, 44,583 trials (291 to 298 per participant), 2,700 reversals. Reward rate 0.750 for the better stimulus and 0.230 for the worse one. Participants chose the better stimulus on 71.0 % of trials.
