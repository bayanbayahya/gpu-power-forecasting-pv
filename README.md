# Predicting the Energy of AI Training Jobs From Their First 10 Minutes, for Solar PV Sizing

Effat College of Engineering, Effat University, Jeddah
Bayan Bayahya and Mayan Bashehab. Supervisor: Dr. Naila Marir.

From the first 10 minutes of an AI training job, can machine learning predict how much energy the job will use, and
does a better prediction give a better solar PV size for a data center? We use 600 labelled GPU jobs from the MIT
SuperCloud dataset (100 from each of six model families), compare three simple baselines with Ridge regression, Random
Forest, XGBoost and a small neural network, test on unseen jobs and on unseen families, and size solar PV for a fleet of
jobs in Holyoke (USA) and Jeddah (Saudi Arabia).

The hypotheses and their success rules were written before the final runs, in `RESEARCH_QUESTIONS.md`.

## Dashboard

```
pip install -r requirements.txt
streamlit run streamlit_app.py
```

Pages: overview, the data, method and success rules, Q1 job energy, how early we can predict, Q2 family label,
Q3 solar planning (Holyoke and Jeddah), an unusual job, a job explorer, a short check of our earlier 1-minute results,
and conclusions. The app reads `data/results_v3` (or the top level of the repository) and, for the short-term check,
`data/results_v2`.

## Notebooks

| Notebook | What it does |
|---|---|
| step2b_download_jobs_v3.ipynb | Picks 100 jobs per family, downloads them from the public S3 bucket, turns them into one-minute averages, and downloads the 2021 sunshine data for Holyoke and Jeddah |
| step2c_download_all_jobs.ipynb | Continues step 2b and downloads all labelled jobs of the six families (for extension H7) |
| step6_job_energy.ipynb | Cleans the jobs, builds the first-10-minute features, runs the baselines and models on both tests, checks the success rules, and runs the solar simulation and the early-prediction curve |
| step6_job_energy_executed.ipynb | The same notebook with the outputs of our final run |
| step7_h4_h5_h6.ipynb | Questions H4 (why single jobs are hard), H5 (scheduler information) and H6 (fleet size), and the learning curve |
| step7_h4_h5_h6_executed.ipynb | The same notebook with the outputs of our run |
| step8_all_jobs.ipynb | Extension H7: the step 6 pipeline on all 3,090 labelled jobs |
| step8_all_jobs_executed.ipynb | The same notebook with the outputs of our run |
| step3_forecast_experiment_v2.ipynb, step5_horizon15_lstm.ipynb | Our earlier 1-minute and 15-minute forecasting study, used for the short-term check |
| original/step2_download_sample.ipynb | Downloads the 58 jobs used by the short-term check |

Run step 2b, then step 6, then step 7, in Google Colab; for H7 also run step 2c and then step 8 (about an hour on
two CPU cores). Step 7 also needs `slurm_v3.csv`, made by the last cell of
step 2b from the scheduler log. With 20 tuning trials and 5 seeds, step 6 takes about 45 minutes on two CPU
cores. The library versions are saved in `environment.json`.

## Main results

- **Q1 (H1 partly supported).** On unseen jobs, XGBoost had a MAPE of 79.6 % against 78.0 % for the best baseline
  (early-power rule), so it did not reach the 20 % improvement we required. Its MAE was reliably lower (0.764 against
  0.974 kWh; 95 % bootstrap interval of the difference from -0.348 to -0.117 kWh).
- **Q2 (H2 not supported).** Adding the model family lowered the MAPE of XGBoost by only 5.2 % on unseen jobs.
- **Q3 (H3 supported).** In 100 fleet simulations (200 jobs per day for 30 days), the calibrated XGBoost predictions
  kept the PV size within ±5 % every time on unseen jobs (mean error -0.5 %). The PV error followed the bias of the
  predictions (Spearman 0.99), not their MAE (-0.35). Without calibration XGBoost had a lower MAPE (59.7 %) but
  under-sized the system by 18.3 %.
- On unseen families, Ridge kept the PV size within ±5 % (mean +0.5 %), while the tree models under-sized it by about
  12 to 14 %.
- With a PUE of 1.4 the fleet needs about 139 kWp of PV in Holyoke and 90 kWp in Jeddah.

Further questions (rules written before running them):

- **H4 (supported).** If the early-power rule knew the true run time, its error per job would fall from 78.0 % to 3.3 %;
  knowing the later power would not help (79.5 %). Run time, chosen by the user, is what limits early prediction.
- **H5 (not supported).** The time limit requested at submission and the queue wait lowered the MAPE of XGBoost only from
  79.6 % to 75.9 %. In this dataset no job had a real time limit, and all 600 jobs came from two user accounts in one job
  array, so the field holds no run-time information.
- **H7 (partly supported).** With all 3,090 labelled jobs, XGBoost had a MAPE of 80.7 % against 99.3 % for the
  early-power rule (18.7 % lower, just short of 20 %), and a reliably lower MAE. With each family weighted equally its
  MAPE fell from 78.5 % (600 jobs) to 71.7 %; for BERT and DistilBERT the simple rule stays better.
- **H6 (supported).** The calibrated ML models size PV within ±5 % in at least 95 % of simulations from 50 jobs a day;
  the best baseline needs 200.

## Data

- S. Samsi et al., "The MIT Supercloud Dataset," IEEE HPEC 2021. https://dcc.mit.edu/data/ (CC BY-NC-ND 4.0)
- Open-Meteo Historical Weather API, hourly shortwave radiation for Holyoke and Jeddah, 2021.

The raw GPU data are not included. The result files contain measured job energies derived from the dataset, so please
check the licence before making the repository public.
