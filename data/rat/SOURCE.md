# Rat reversal data

**Source.** Alsiö et al., "Research data supporting Dopamine D2-like receptor stimulation blocks negative feedback in visual and spatial reversal learning in the rat: behavioural and computational evidence", Apollo, University of Cambridge. doi:[10.17863/CAM.80290](https://doi.org/10.17863/CAM.80290), https://www.repository.cam.ac.uk/handle/1810/332943. We use `Alsio_2019_quinpirole_PRL.csv` (cohort VI) from `Alsio 2019 Psychopharm.zip`.

**Licence.** CC-BY 4.0.

**Paper to cite.** Alsiö, J., Phillips, B. U., Sala-Bayo, J., Nilsson, S. R. O., Calafat-Pla, T. C., Rizwand, A., Plumbridge, J. M., Lopez-Cruz, L., Dalley, J. W., Cardinal, R. N., Mar, A. C. & Robbins, T. W. (2019). Dopamine D2-like receptor stimulation blocks negative feedback in visual and spatial reversal learning in the rat: behavioural and computational evidence. *Psychopharmacology* 236, 2307–2323. doi:10.1007/s00213-019-05296-y.

**Task.** Spatial probabilistic reversal learning with two levers. The better lever is rewarded on about 80 % of trials and the other on about 20 %. The better lever switches after 8 correct choices in a row. Each rat was tested once at each dose of the D2/D3 agonist quinpirole (0, 0.025, 0.1 and 0.25 mg/kg), up to 200 trials per test.

**Columns used.** `id` → subject (`r01`–`r12`), `dose` → session (`dose_0`, `dose_0.025`, `dose_0.1`, `dose_0.25`), `trial_number` → trial, `choice` → choice, `outcome` → reward, `reversal_code` → better_arm (1 → arm 1, 4 → arm 0; checked against `was_the_optimal_side_chosen` on every trial).

**Cleaning.** The raw file has 9,600 rows (12 rats × 4 doses × 200). 1,841 rows are empty in every outcome column. In every test they come after the last completed trial, so they are trials the rat did not reach, and they were dropped. Nothing else was dropped. Each dose test is treated as one session, so the models restart at the start of each test. The order in which the four tests were run is not in the file, so sessions are ordered by dose.

**After cleaning** (`data/rat/trials.csv.gz`, built by `hopfield_rl/rat.py`): 12 rats, 48 sessions, 7,759 trials (434 to 780 per rat), 191 reversals. Reward rate 0.791 on the better lever and 0.204 on the worse lever. The rats chose the better lever on 63.3 % of trials. The drug-free tests alone have 2,249 trials (103 to 200 per rat).

**Caveat.** Three of the four sessions are under quinpirole, which the paper reports impairs reversal learning. The fits pool the four doses so that each rat has enough trials.
