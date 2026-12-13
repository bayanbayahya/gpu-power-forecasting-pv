# Changes in version 3

Version 3 follows our supervisor's fix plan. The research question changed from forecasting GPU power one minute ahead
to predicting the energy of a whole job from its first 10 minutes, because short-term power was very hard to improve on
and says little about the energy a data center has to plan for.

1. **Questions and success rules first.** `RESEARCH_QUESTIONS.md` states the three hypotheses and the rules for
   "supported", "partly supported" and "not supported". It was written before the final runs; two notes added later
   explain the calibration (after a pilot) and the log-scale size features (after a failure in the first final run).
2. **More jobs.** 600 jobs, 100 per family, each running at least 30 minutes, with all GPUs of a job added together
   (`step2b_download_jobs_v3.ipynb`).
3. **Features from the first 10 minutes only**, and the target is the energy used after minute 10.
4. **Three baselines** (family average, early-power rule, global median), computed on the training jobs of each fold.
5. **Four models with the same tuning.** Ridge, Random Forest, XGBoost and an MLP, each with 20 random-search trials and
   5 seeds; results are reported as mean ± SD over seeds.
6. **Two tests.** Test A: 5 folds, each job in one fold. Test B: leave one family out. MAE, MAPE and Bias for both, and a
   percentile bootstrap over jobs (1,000 resamples) against the best baseline.
7. **Calibration.** Predictions from a log model are too low on average once converted back to kWh, so each model is
   scaled so that its total for the training jobs is right. Uncalibrated results are reported too.
8. **Fleet solar simulation.** 200 jobs per day for 30 days, PUE 1.4 (also 1.2 and 1.6), 100 repeats, for Holyoke and
   Jeddah.
9. **Early-prediction curve** after 5, 10, 20 and 30 minutes, and the unusual VGG job kept and shown.
10. **New dashboard** built around the new questions, with the earlier one-minute results kept as a short-term check.
    In that check we show one Ridge row, because Ridge on the next value and Ridge on the change are the same linear
    model (2.49 and 2.49 W on unseen jobs), and we quote only the means of the 5 repeated runs, so the numbers are the
    same in the app and the paper.
11. **Further questions H4 to H6** (`step7_h4_h5_h6.ipynb`), with rules written before running them: where the
    per-job error comes from, whether scheduler information helps, and how many jobs a day a fleet needs.
12. **Clean-up.** Removed files that no part of the study uses any more: the solar notebook of the earlier 1-minute
    study (step 4), the first versions of steps 1, 3 and 4, about 20 old result files, and one figure of the paper
    (PV error against bias), whose point is now made by the fleet-size figure. The H5 and short-term sections of the
    paper were shortened. H2 and H5 stay, because their rules were set before their tests.
13. **Extension H7** (`step2c_download_all_jobs.ipynb`, `step8_all_jobs.ipynb`): the study repeated with all 3,090
    labelled jobs, motivated by a learning curve (now in step 7), with its rule written before the run.
14. **Paper.** Rewritten for the new question. Its numbers and tables are filled in by a script from the result files.
    Affiliation changed to Effat College of Engineering, Effat University.

# Changes in version 2

Version 2 of our notebooks runs the same experiment as version 1: the same 58 jobs, cleaning rules, features, models,
settings and PV calculation. We made these changes after checking that our results could be reproduced, and after the
Phase 1 feedback.

## Why we made a version 2

When we reran the first notebook in a different environment, the persistence results and the XGBoost results on
unseen families were identical, but the grouped results and all Random Forest results changed:

| Unseen jobs, MAE (W) | First run | Rerun |
|---|---|---|
| Persistence | 2.633 | 2.633 |
| Random Forest | 5.740 | 6.586 |
| XGBoost | 9.827 | 12.228 |
| XGBoost with family | 11.024 | 17.846 |
| RF Delta | 3.325 | 2.872 |

There were two reasons. The folds are shuffled differently in different scikit-learn versions (only 10 of 58 jobs stayed
in the same fold), and Random Forest gave different predictions on the same data in a different version. The ranking of
the models stayed the same, but the exact numbers could not be repeated.

## Forecasting notebook (step 3)

1. Results are written to a new folder, `results_v2`, so the files from the first run are kept.
2. The library versions are saved in `environment.json`.
3. The job-to-fold assignment is saved in `fold_assignment.csv` and reused. The first time, it is taken from our original
   prediction file, so the folds match the paper.
4. All models are trained in one function, so they always use the same training and test data. Before, the delta models
   were trained separately and merged afterwards.
5. The per-family, per-fold and per-job tables now include every model. The old tables were saved before the delta
   models were added.
6. The grouped test is repeated with 5 fold seeds and the leave-one-family-out test with 5 model seeds. We report the
   mean and standard deviation.
7. Confidence intervals are computed by resampling whole jobs 2,000 times, because rows from the same job are not
   independent. We also count on how many jobs each model beats persistence.
8. We check the effect of one unusual VGG job (job 45939532464390), which runs at about 40 W with about 95% GPU
   utilization and makes up about 10.6% of all rows.
9. The family label comparison (Q2) is saved as one table.
10. Ridge regression (direct and delta) was added as a simple linear baseline, as suggested in the Phase 1 feedback.
11. We checked whether a seasonal-naive baseline ("same time yesterday") could be used. It cannot: the longest GPU series
    lasts 1,318 minutes and the median 104 minutes, so no series covers a full day.

## PV notebook (step 4)

1. It reads the predictions from `results_v2`.
2. ERA5 can be requested explicitly by setting `ERA5_EXPLICIT = True`. Our first download did not name a weather model.
3. It checks that the relative PV error equals the absolute bias divided by the mean power.
4. It adds a tolerance test for H3: the share of GPU series with a PV error within 1, 2, 5 and 10%.
5. The figure uses a legend instead of text labels.

## New notebook (step 5): 15 minutes ahead

Following the Phase 1 feedback, we added a forecast 15 minutes ahead with a small LSTM (one layer of 32 units, reading the
last 30 minutes, trained 5 times with different seeds). It uses the same folds and tests as step 3. All models are scored
on the same 26,095 rows from 52 jobs.

| 15 minutes ahead, MAE (W) | Unseen jobs | Unseen families |
|---|---|---|
| Persistence | 3.04 | 3.04 |
| Ridge Delta | 3.21 | 3.11 |
| LSTM (mean of 5 seeds) | 3.52 ± 0.28 | 3.68 ± 0.32 |
| RF Delta | 4.04 | 4.85 |
| XGBoost Delta | 8.74 | 5.89 |

## Main results of version 2

- Ridge regression is the most accurate model at 1 minute ahead: 2.49 ± 0.03 W on unseen jobs and 2.46 W on unseen
  families, against 2.63 W for persistence. It beats persistence on 35 and 37 of the 58 jobs, but the confidence interval
  includes zero, so the difference is not significant.
- Random Forest and XGBoost are significantly worse than persistence. Without the unusual VGG job, XGBoost's error on
  unseen jobs drops from 9.83 to 3.99 W.
- Ridge has a lower MAE than persistence but a larger PV error (0.58% against 0.05%), which supports our point that MAE
  does not decide planning accuracy.
- At 15 minutes ahead persistence still has the lowest MAE, while the LSTM has the lowest RMSE (about 9.3 W against
  10.3 W).
