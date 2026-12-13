# Research questions, hypotheses and success rules

Written before the final experiments were run. These rules are not changed after seeing the
results. Everything below refers to predicting the **energy of a whole AI training job from its first 10 minutes**.

## Main question

From the first 10 minutes of an AI training job, can machine learning predict the job's energy, and does a better
prediction lead to a better solar PV size for a data center?

## Definitions

- **Target:** the energy a job uses after minute 10, in kWh (all GPUs of the job added together). For the solar step we
  add the measured energy of the first 10 minutes, so the solar step uses each job's total energy.
- **Inputs:** only what is measured in the first 10 minutes of the job (after its idle start is removed).
- **Baselines** (all computed on the training jobs of each fold only):
  1. Family average: mean energy of the training jobs from the same family. For an unseen family (Test B) this becomes
     the average of all training jobs.
  2. Early-power rule: mean power in the first 10 minutes × the median remaining duration of the training jobs
     (same family if available, otherwise all jobs).
  3. Global median: the median energy of all training jobs.
- **Best baseline:** the baseline with the lowest MAPE in a given test.
- **Models:** Ridge regression, Random Forest, XGBoost and a small neural network (MLP, two hidden layers), each with
  20 random-search tuning trials scored by cross-validation inside the training jobs, and 5 seeds.
- **Tests:** Test A, unseen jobs (5-fold cross-validation with the job as the group); Test B, unseen families
  (leave-one-family-out, 6 folds).
- **Metrics:** MAE (kWh); MAPE (%), the mean of |predicted − true| / true × 100 over jobs; Bias (%), the total
  predicted energy minus the total true energy, divided by the total true energy, × 100.
- **Significance:** percentile bootstrap over jobs (1,000 resamples) of the difference in MAE between a model and the
  best baseline; 95 % interval.

## Q1 Prediction

Can ML predict a job's energy from its first 10 minutes better than simple baselines?

**H1 success rule:** in Test A, the best ML model has a MAPE at least **20 % lower** (relative) than the best baseline,
**and** the 95 % bootstrap interval of its MAE difference from the best baseline lies entirely below zero.
If only one of the two parts holds, H1 is partly supported.

## Q2 Workload knowledge

Does adding the AI model family (six yes/no flags) improve the prediction, especially for families never seen in
training?

**H2 success rule:** adding the family flags lowers the MAPE of the best ML model by at least **10 %** (relative) in
Test A. In Test B the family of the test jobs is unknown (all flags are zero), so we expect **no** gain there (less than
10 %). H2 is supported only if both parts hold.

## Q3 Planning

How large is the solar PV sizing error caused by each model's energy predictions, for a realistic fleet of jobs?

**Fleet simulation:** 200 jobs per day, drawn at random from the test predictions, for 30 days; daily energy × PUE
(1.4, also 1.2 and 1.6); PV size = mean daily energy ÷ (peak sun hours × 0.8); compared with the PV size from the true
energies of the same jobs; repeated 100 times; Holyoke and Jeddah sunshine.

**H3 success rule:** the best ML model keeps the fleet PV sizing error within **±5 %** in at least **95 %** of the 100
simulations in Test A, and the model ranking by |PV error| follows the ranking by |Bias| rather than by MAE
(Spearman correlation with |Bias| higher than with MAE).

Note: the relative PV error does not depend on PUE or on the location's sunshine, because both multiply the predicted and
the true energy equally. They change the size of the system in kWp, and therefore the absolute error in kWp, which we
report for Holyoke and Jeddah.

## Note added after a pilot run on the 58 earlier jobs and before the final runs

The pilot showed that models trained on log(energy) under-predict the total energy by about 17 % when their output is
converted back with exp(), because exp() of an average log value is lower than the average value. We first tried the
smearing correction (Duan, 1983); on the pilot it over-corrected (about +15 % to +20 %), because a few very large jobs
dominate the total. We therefore calibrate each ML model with one factor chosen so that the total predicted energy of its
training jobs matches their true total, estimated with cross-validation inside the training jobs only. On the pilot this
brought the bias to about +4 % for the tree models, while MAPE rose (for example from 61 % to 85 % for Random Forest).
The calibrated predictions are the main result, because the study is about planning, where the total matters; the
uncalibrated predictions are reported as well. The questions, hypotheses and success rules above are unchanged.

## Note added during the final run

The first final run on the 600 jobs produced numerically invalid predictions from Ridge and the neural network (more
than 10^15 kWh) for a handful of BERT jobs that use 64 to 424 GPUs and draw up to 45 kW, far outside the range of the
other jobs. A model that is linear in raw power, trained on log(energy), extrapolates without limit for such jobs. We
therefore (1) give the size features (mean, spread, lowest and highest power, number of GPUs) to all models as
log(1 + x), and the power trend as a signed log, and (2) do not let any prediction go beyond the smallest or largest
energy seen in the training jobs of that fold. Both steps use training data only. All models were run again from the
start with these changes. The questions, hypotheses and success rules above are unchanged.

## Further questions H4 to H6, written before running them

These questions were added after the main results, to explain them. H1 to H3 and their verdicts stay as they are.

**H4 (why single jobs are hard).** The remaining energy of a job is its mean remaining power times its remaining run
time. We give the early-power rule one of the two true values in turn, on Test A:
(a) true remaining run time × mean power of the first 10 minutes, and
(b) true mean remaining power × median remaining run time of the training jobs of that family.
*Rule:* run time is the main source of error if (a) lowers the MAPE of the early-power rule by at least 50 % (relative)
and (b) lowers it by less than 20 %.

**H5 (information the scheduler already has).** When a job is submitted, the user states a time limit. This is known
before the job starts, so it is a fair input. We add the requested time limit (and the time between submission and
start) to the first-10-minute features and run the same four models, tuning and seeds.
*Rule:* supported if, in Test A, the time limit lowers the MAPE of the best ML model by at least 20 % (relative to the
same model without it) and the 95 % percentile-bootstrap interval of the MAE difference lies entirely below zero. As a
secondary check we also report whether the model with the time limit meets the H1 rule against the best baseline.

**H6 (how many jobs a fleet needs).** We repeat the fleet simulation (Test A predictions, 30 days, 100 repeats) with
1, 2, 5, 10, 20, 50, 100 and 200 jobs per day. For each method, N* is the smallest of these fleet sizes at which the PV
size stays within ±5 % in at least 95 % of the simulations (and at every larger size). With few jobs, the spread of the
per-job errors matters; with many jobs, only the bias is left.
*Rule:* supported if the calibrated best ML model has a smaller N* than the best baseline.

## Extension H7, written before running it

A learning curve on the 600 jobs (XGBoost, Test A, trained on 20 % to 100 % of the training jobs) showed the per-job
error still falling as jobs were added (MAPE 103 % with 96 training jobs, 79 % with 480). We therefore repeat the study
with all labelled jobs that run at least 30 minutes after their idle start (up to about 3,300 jobs, not balanced by
family).

**H7 (more data).** Same pipeline as step 6: first-10-minute features (without the family flags), the three baselines,
the four models with 20 random-search trials and 5 seeds, Test A (5 folds stratified by family, each job in one fold)
and Test B (leave one family out).
*Rule:* supported if, in Test A, the best ML model has a MAPE at least 20 % lower than the best baseline and the 95 %
percentile-bootstrap interval (1,000 resamples over jobs) of its MAE difference lies entirely below zero; one part only
is partly supported. Because U-Net jobs will be the largest group, we also report the MAPE averaged per family (each
family weighted equally) and the fleet PV sizing error as in H3. H1 keeps its verdict on the 600 jobs.
