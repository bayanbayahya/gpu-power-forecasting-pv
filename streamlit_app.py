"""
Predicting the energy of AI training jobs from their first minutes, for solar PV planning: results dashboard
Effat College of Engineering, Effat University
Bayan Bayahya & Mayan Bashehab | Supervisor: Dr. Naila Marir

Run locally:  streamlit run streamlit_app.py
Main numbers come from data/results_v3 (or the repository root), produced by step6_job_energy.ipynb.
The short-term check page uses the earlier one-minute results in data/results_v2 (or the repository root).
"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from streamlit import config as _st_config

for _k, _v in {"theme.base": "light", "theme.primaryColor": "#257de0", "theme.backgroundColor": "#ffffff",
               "theme.secondaryBackgroundColor": "#f5f8fd", "theme.textColor": "#191919"}.items():
    try:
        _st_config.set_option(_k, _v)
    except Exception:
        pass

ROOT = Path(__file__).parent
DATA = ROOT / "data" / "results_v3"
if not (DATA / "summary.csv").exists():          # files uploaded to the top level of the repository
    DATA = ROOT
OLD = ROOT / "data" / "results_v2"
if not (OLD / "repeated_cv.csv").exists():
    OLD = ROOT

st.set_page_config(page_title="AI Job Energy & Solar Planning", page_icon=":material/bolt:", layout="wide",
                   initial_sidebar_state="expanded")

# ------------------------------------------------------------------ palette & names
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE, AQUA, RED, NAVY, VIOLET, MAGENTA, GRAY = ("#257de0", "#f47230", "#00b894", "#ec4647", "#0e3d7e",
                                                         "#6a4ce2", "#ee7fac", "#9aa5b1")
SEQ_BLUES = ["#eef5fe", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
A, B = "test_a_unseen_jobs", "test_b_unseen_families"
SCHEMES = [A, B]
SCHEME_NAME = {A: "Test A · unseen jobs", B: "Test B · unseen families"}
SCHEME_SHORT = {A: "Unseen jobs", B: "Unseen families"}
SCHEME_COLOR = {A: BLUE, B: ORANGE}
BASELINES = ["global_median", "family_average", "early_power_rule"]
ML = ["ridge", "random_forest", "xgboost", "mlp"]
NAME = {"global_median": "Global median", "family_average": "Family average",
        "early_power_rule": "Early-power rule", "ridge": "Ridge", "random_forest": "Random Forest",
        "xgboost": "XGBoost", "mlp": "Neural network (MLP)"}
for _m in ML:
    NAME[f"{_m}_uncal"] = f"{NAME[_m]}, uncalibrated"
COLOR = {"global_median": GRAY, "family_average": "#6aabf1", "early_power_rule": NAVY,
         "ridge": VIOLET, "random_forest": AQUA, "xgboost": ORANGE, "mlp": MAGENTA}
FAMILY_NAME = {"bert": "BERT", "distilbert": "DistilBERT", "inception": "Inception",
               "resnet": "ResNet", "unet": "U-Net", "vgg": "VGG"}
FAMILY_TASK = {"bert": "Language", "distilbert": "Language", "inception": "Image classification",
               "resnet": "Image classification", "unet": "Image segmentation", "vgg": "Image classification"}
SITE_NAME = {"holyoke": "Holyoke, USA", "jeddah": "Jeddah, Saudi Arabia"}
OUTLIER = "45939532464390"


def nm(m):
    return NAME.get(m, m)


# ------------------------------------------------------------------ CSS
st.markdown("""
<style>
html, body, [class*="css"] { font-family: system-ui, -apple-system, "Segoe UI", sans-serif; }
.block-container { padding-top: 3.4rem; max-width: 1220px; }
#MainMenu, footer { visibility: hidden; }
section[data-testid="stSidebar"] { background: #f5f8fd; border-right: 1px solid #e3eaf5; }
.hero { background: linear-gradient(120deg, #0e3d7e 0%, #1b64be 55%, #338ced 100%); color: #fff;
        border-radius: 18px; padding: 2.1rem 2.3rem 1.8rem; margin-bottom: 1.3rem; }
.hero h1 { color: #fff; font-size: 2.1rem; line-height: 1.2; margin: 0 0 .6rem; font-weight: 750; }
.hero p { color: #dbe9fb; font-size: 1.02rem; margin: 0; }
.hero .tag { display: inline-block; background: rgba(255,255,255,.16); color: #fff; border-radius: 999px;
             padding: .18rem .75rem; font-size: .78rem; margin-bottom: .9rem; letter-spacing: .02em; }
.page-title { font-size: 1.85rem; font-weight: 750; margin: .1rem 0 .2rem; color: #191919; }
.page-step { color: #257de0; font-weight: 650; font-size: .85rem; letter-spacing: .06em; text-transform: uppercase; }
.key { background: #eef5fe; border: 1px solid #cce3fd; border-left: 5px solid #257de0; border-radius: 12px;
       padding: .95rem 1.2rem; margin: .7rem 0 1.3rem; font-size: 1.05rem; color: #191919; }
.key b { color: #0e3d7e; }
.card { background: #fff; border: 1px solid #e7e7e7; border-radius: 14px; padding: 1.05rem 1.15rem;
        height: 100%; box-shadow: 0 1px 3px rgba(11,11,11,.04); }
.card h4 { margin: 0 0 .35rem; font-size: 1.02rem; color: #191919; }
.card p { margin: 0; color: #4a4a4a; font-size: .93rem; line-height: 1.45; }
.kpi { background: #fff; border: 1px solid #e7e7e7; border-radius: 14px; padding: .95rem 1.1rem;
       box-shadow: 0 1px 3px rgba(11,11,11,.04); }
.kpi .v { font-size: 1.95rem; font-weight: 750; color: #0e3d7e; line-height: 1.1; }
.kpi .l { color: #666; font-size: .86rem; margin-top: .25rem; }
.answer { border-radius: 14px; padding: 1rem 1.15rem; height: 100%; border: 1px solid #e7e7e7; background: #fff; }
.answer .q { font-size: .78rem; font-weight: 700; letter-spacing: .06em; color: #666; text-transform: uppercase; }
.answer .a { font-size: 1.12rem; font-weight: 700; margin: .25rem 0 .35rem; }
.answer p { margin: 0; color: #4a4a4a; font-size: .92rem; }
.pill { display: inline-block; border-radius: 999px; padding: .1rem .6rem; font-size: .78rem; font-weight: 650; }
.no { background: #fdecec; color: #b52b2c; } .yes { background: #e6f6ea; color: #006c10; }
.part { background: #fff4e0; color: #8a5a00; }
.rule { background: #fff; border: 1px solid #e7e7e7; border-radius: 12px; padding: .8rem 1rem; margin: .45rem 0; }
.rule b { color: #0e3d7e; }
.small { color: #666; font-size: .86rem; }
.flow { display: flex; flex-wrap: wrap; gap: .5rem; align-items: center; margin: .4rem 0 .2rem; }
.flow .box { background: #fff; border: 1px solid #d9e6f8; border-radius: 12px; padding: .6rem .8rem; font-size: .86rem;
             text-align: center; min-width: 120px; flex: 1; }
.flow .box b { display: block; color: #0e3d7e; font-size: .9rem; margin-bottom: .15rem; }
.flow .arr { color: #9dc8f7; font-size: 1.3rem; }
</style>""", unsafe_allow_html=True)


def style(fig, height=380, legend=True):
    fig.update_layout(
        template="plotly_white", height=height, margin=dict(l=10, r=10, t=95 if legend else 45, b=10),
        font=dict(family="system-ui, -apple-system, Segoe UI, sans-serif", color=INK, size=13),
        title_font=dict(size=15), title_y=0.98, title_yanchor="top", plot_bgcolor="#ffffff", paper_bgcolor="#ffffff",
        showlegend=legend, legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, font=dict(color=INK2)),
        hoverlabel=dict(bgcolor="#ffffff", font_color=INK, bordercolor=AXIS))
    fig.update_xaxes(gridcolor=GRID, linecolor=AXIS, tickfont=dict(color=INK2), title_font=dict(color=INK2), zeroline=False)
    fig.update_yaxes(gridcolor=GRID, linecolor=AXIS, tickfont=dict(color=INK2), title_font=dict(color=INK2), zeroline=False)
    return fig


def md(html):
    st.markdown(html, unsafe_allow_html=True)


def bold(t):
    return re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", t)


def header(step, title, key=""):
    box = f'<div class="key">{bold(key)}</div>' if key else '<div style="height:.8rem"></div>'
    md(f'<div class="page-step">{step}</div><div class="page-title">{title}</div>{box}')


def cards(items, cols=None):
    c = st.columns(cols or len(items))
    for col, (h, p) in zip(c, items):
        col.markdown(f'<div class="card"><h4>{h}</h4><p>{bold(p)}</p></div>', unsafe_allow_html=True)


def kpis(items):
    c = st.columns(len(items))
    for col, (v, l) in zip(c, items):
        col.markdown(f'<div class="kpi"><div class="v">{v}</div><div class="l">{l}</div></div>', unsafe_allow_html=True)


def explain(text):
    with st.expander("Explanation"):
        st.markdown(text)


def verdict_pill(v):
    cls = {"supported": "yes", "partly supported": "part"}.get(v, "no")
    return f'<span class="pill {cls}">{v.capitalize()}</span>'


# ------------------------------------------------------------------ data
@st.cache_data
def load(name, folder=None, **kw):
    return pd.read_csv((folder or DATA) / name, **kw)


@st.cache_data
def load_json(name):
    return json.loads((DATA / name).read_text())


jobs = load("jobs_clean.csv", dtype={"job": str})
summary = load("summary.csv")
boot = load("bootstrap_vs_best_baseline.csv")
fam_mape = load("per_family_mape.csv")
curve = load("early_prediction_curve.csv")
solar = load("solar_summary.csv")
sims = load("solar_simulations.csv")
h3c = load("h3_correlations.csv")
preds = load("predictions_seed_mean.csv", dtype={"job": str})
outl = load("outlier_job.csv", dtype={"job": str})
H = load_json("hypotheses.json")
BM = load_json("best_models.json")
PSH = load_json("peak_sun_hours.json")
SITES = [s for s in ["holyoke", "jeddah"] if s in PSH]
N_JOBS = len(jobs)
BEST_ML = BM["best_ml"]
BEST_BASE = BM["best_baseline"]


def srow(scheme, model, features="base"):
    r = summary[(summary.scheme == scheme) & (summary.model == model) & (summary.features == features)]
    return r.iloc[0] if len(r) else None


def pm(mean, sd, f="{:.1f}"):
    mean = 0.0 if f.format(mean).lstrip("-").strip("0.") == "" else mean
    sd = 0.0 if not pd.isna(sd) and f.format(sd).strip("0.") == "" else sd
    return f.format(mean) if pd.isna(sd) else f"{f.format(mean)} ± {f.format(sd)}"


H1, H2, H3 = H["H1"], H["H2"], H["H3"]
FU = load_json("h4_h5_h6.json") if (DATA / "h4_h5_h6.json").exists() else None
H4, H6 = (FU["H4"], FU["H6"]) if FU else (None, None)
H5 = FU.get("H5") if FU else None
H7 = load_json("h7_result.json") if (DATA / "h7_result.json").exists() else None
bA, mA = srow(A, BEST_BASE[A]), srow(A, BEST_ML[A])

# ------------------------------------------------------------------ navigation
PAGES = ["Overview", "The data", "Method and success rules", "Q1 Job energy", "Why single jobs are hard", "Scheduler information", "More data",
         "How early can we predict?", "Q2 Family label", "Q3 Solar planning", "Fleet size", "Unusual job", "Job explorer",
         "Short-term check", "Conclusions"]
if "page" not in st.session_state:
    st.session_state.page = PAGES[0]


def go_to(i):
    st.session_state.page = PAGES[i]


with st.sidebar:
    md('<div style="font-size:1.15rem;font-weight:750;color:#0e3d7e;margin:.2rem 0 .1rem">AI Job Energy and Solar Planning</div>'
       '<div class="small">Effat College of Engineering, Effat University</div>')
    st.radio("Go to", PAGES, key="page", label_visibility="collapsed")
    st.divider()
    md('<div class="small"><b>Bayan Bayahya</b> & <b>Mayan Bashehab</b><br>Supervisor: Dr. Naila Marir<br><br>'
       'Data: MIT SuperCloud GPU telemetry · Open-Meteo irradiance 2021 (Holyoke, USA and Jeddah, Saudi Arabia)</div>')

page = PAGES.index(st.session_state.page)
PG = PAGES[page]


def nav_buttons():
    st.write("")
    a, _, b = st.columns([1, 4, 1])
    if page > 0:
        a.button(f"← {PAGES[page - 1]}", on_click=go_to, args=(page - 1,), width="stretch")
    if page < len(PAGES) - 1:
        b.button(f"{PAGES[page + 1]} →", on_click=go_to, args=(page + 1,), type="primary", width="stretch")


Q1_TEXT = (f"Best ML model ({nm(H1['best_ml'])}) MAPE {mA.MAPE_pct_mean:.1f} % vs {bA.MAPE_pct_mean:.1f} % for the best "
           f"baseline ({nm(H1['best_baseline'])}): {abs(H1['MAPE_reduction_pct']):.0f} % {'lower' if H1['MAPE_reduction_pct'] >= 0 else 'higher'} "
           f"(rule: at least 20 % lower). "
           f"MAE difference 95 % interval: {H1['ci_low']:+.2f} to {H1['ci_high']:+.2f} kWh.")
def _chg(g):
    return f"{'lowered' if g >= 0 else 'raised'} the MAPE of"


Q2_TEXT = (f"Family flags {_chg(H2['family_gain_test_a_pct'])} {nm(H2['model_test_a'])} by {abs(H2['family_gain_test_a_pct']):.1f} % "
           f"on unseen jobs (rule: at least 10 % lower), and {_chg(H2['family_gain_test_b_pct'])} {nm(H2['model_test_b'])} by "
           f"{abs(H2['family_gain_test_b_pct']):.1f} % on unseen families.")
Q4_TEXT = (f"Knowing the true run time would cut the error of the early-power rule from {H4['mape_rule']:.0f} % to "
           f"{H4['mape_rule'] * (1 - H4['drop_known_run_time_pct'] / 100):.1f} %; knowing the later power would not help "
           f"({H4['mape_rule'] * (1 - H4['drop_known_power_pct'] / 100):.1f} %).") if H4 else ""
Q5_TEXT = (f"The requested time limit and queue wait changed the MAPE of {nm(H5['model'])} from {H5['MAPE_without']:.1f} % to "
           f"{H5['MAPE_with']:.1f} % (rule: at least 20 % lower), because none of the jobs had a real time limit.") if H5 else ""
Q7_TEXT = (f"With all {H7['n_jobs']:,} jobs, {nm(H7['best_ml'])} had a MAPE of {H7['MAPE_best_ml']:.1f} % against "
           f"{H7['MAPE_best_baseline']:.1f} % for the {nm(H7['best_baseline']).lower()}: {abs(H7['MAPE_reduction_pct']):.1f} % "
           f"{'lower' if H7['MAPE_reduction_pct'] >= 0 else 'higher'} (rule: at least 20 % lower).") if H7 else ""
Q6_TEXT = (f"{nm(H6['best_ml'])} sizes PV within ±5 % reliably from {H6['n_star_best_ml']} jobs a day; the best baseline "
           f"({nm(H6['best_baseline'])}) needs {H6['n_star_best_baseline'] or 'more than 200'}.") if H6 else ""
Q3_TEXT = (f"{nm(H3['model'])} kept the fleet PV size within ±5 % in {H3['within_5pct_of_sims']:.0f} % of 100 simulations "
           f"(rule: 95 %). PV error follows bias (Spearman {H3['rho_bias']:.2f}) more than MAE ({H3['rho_mae']:.2f}).")

# ================================================================== 0 overview
if PG == 'Overview':
    md(f"""<div class="hero"><span class="tag">EFFAT COLLEGE OF ENGINEERING · EFFAT UNIVERSITY</span>
    <h1>From the first 10 minutes of an AI training job, can machine learning predict its energy, and does a better
    prediction give a better solar PV size?</h1>
    <p>We predict the energy of {N_JOBS} real GPU training jobs from six AI model families, test the predictions on
    jobs and on whole families the models never saw, and turn them into the solar PV size a data center would need in
    Holyoke (USA) and Jeddah (Saudi Arabia).</p></div>""")
    kpis([(f"{N_JOBS}", "AI training jobs, 100 per family"), ("6", "model families (language and vision)"),
          ("3 + 4", "baselines + ML models, each tuned the same way"), ("2", "solar sites, 100 fleet simulations each")])
    st.write("")
    st.subheader("Research questions and answers")
    c = st.columns(3)
    for col, (q, sub, h, txt) in zip(c, [
            ("Q1 · Prediction", "Does ML beat simple rules?", H1, Q1_TEXT),
            ("Q2 · Workload knowledge", "Does knowing the model family help?", H2, Q2_TEXT),
            ("Q3 · Planning", "Is the solar size close enough?", H3, Q3_TEXT)]):
        col.markdown(f'<div class="answer"><div class="q">{q}</div><div class="small">{sub}</div>'
                     f'<div class="a">{verdict_pill(h["verdict"])}</div><p>{txt}</p></div>', unsafe_allow_html=True)
    if FU:
        st.write("")
        items = [("H4 · Error source", "Why are single jobs hard?", H4, Q4_TEXT),
                 ("H5 · Scheduler information", "Does the scheduler know the run time?", H5, Q5_TEXT),
                 ("H6 · Fleet size", "How big must the fleet be?", H6, Q6_TEXT)]
        if H7:
            items.append(("H7 · More data", "Do more jobs lower the error?", H7, Q7_TEXT))
        c = st.columns(len(items))
        for col, (q, sub, h, txt) in zip(c, items):
            col.markdown(f'<div class="answer"><div class="q">{q}</div><div class="small">{sub}</div>'
                         f'<div class="a">{verdict_pill(h["verdict"])}</div><p>{txt}</p></div>', unsafe_allow_html=True)
    st.write("")
    st.subheader("Who benefits")
    cards([("Data center planners", "Can size solar panels and storage from a forecast of the energy that queued jobs "
            "will use, instead of from the nameplate power of the GPUs."),
           ("Schedulers", "Can move long, energy-hungry jobs to sunny hours once the first minutes show how big they are."),
           ("Researchers", "Get an honest test of early energy prediction on jobs and model families the models "
            "never saw, with the rules fixed before the results.")])
    st.write("")
    st.subheader("How the study works")
    md("""<div class="flow">
      <div class="box"><b>1 · Measure</b>GPU power, use, memory and temperature every 100 ms</div><div class="arr">→</div>
      <div class="box"><b>2 · Watch 10 minutes</b>summary features from the start of each job</div><div class="arr">→</div>
      <div class="box"><b>3 · Predict</b>energy still to come, 3 baselines and 4 ML models</div><div class="arr">→</div>
      <div class="box"><b>4 · Test</b>unseen jobs and unseen families</div><div class="arr">→</div>
      <div class="box"><b>5 · Plan</b>fleet solar size for 2 sites</div></div>""")
    nav_buttons()

# ================================================================== 1 data
elif PG == 'The data':
    header("The data", f"{N_JOBS} AI training jobs from MIT SuperCloud",
           "Every job was recorded by nvidia-smi every 100 ms on V100 GPUs. We took **100 jobs from each of 6 model "
           "families**, kept only jobs that ran at least **30 minutes**, and added up all GPUs of a job.")
    d = jobs.copy()
    d["Family"] = d.family.map(FAMILY_NAME)
    t = d.groupby("Family").agg(**{"Jobs": ("job", "size"), "GPUs": ("n_gpus", "median"), "Minutes": ("minutes", "median"),
                                   "kWh": ("energy_kwh", "median"), "Max kWh": ("energy_kwh", "max")}).reset_index()
    t.insert(1, "Task", t.Family.map({v: FAMILY_TASK[k] for k, v in FAMILY_NAME.items()}))
    kpis([(f"{d.energy_kwh.sum():,.0f} kWh", "measured energy, all jobs"), (f"{d.minutes.median():.0f} min", "median job length"),
          (f"{d.energy_kwh.median():.2f} kWh", "median energy per job"), (f"{d.n_gpus.max():.0f}", "largest number of GPUs in a job")])
    st.write("")
    c1, c2 = st.columns([1.15, 1])
    with c1:
        fig = go.Figure()
        for f in FAMILY_NAME:
            x = d[d.family == f]
            fig.add_trace(go.Box(y=x.energy_kwh, name=FAMILY_NAME[f], marker_color=BLUE, boxpoints="outliers",
                                 line=dict(width=1.5), hovertemplate="%{y:.2f} kWh<extra></extra>"))
        fig.update_yaxes(type="log", dtick=1, title="Energy per job (kWh, log scale)")
        st.plotly_chart(style(fig, 400, legend=False).update_layout(title="Job energy by family"), width="stretch")
    with c2:
        st.dataframe(t.round(2), hide_index=True, width="stretch")
        md('<div class="small">GPUs, minutes and kWh are medians per family. Energies span more than two orders of magnitude, so the models learn the logarithm of '
           'the energy and report errors back in kWh.</div>')
    explain("""
- **Source:** MIT SuperCloud Datacenter Challenge, labelled GPU jobs (public, CC BY-NC-ND 4.0).
- **Selection:** jobs already used in our earlier work first, then the rest taken in turn from each model variant
  (for example VGG-11, VGG-16, VGG-19) so no single variant dominates a family.
- **Cleaning:** one-minute averages per GPU; GPUs with fewer than 80 % of the expected readings in a minute are dropped
  for that minute; short gaps inside a GPU's series are filled by straight-line interpolation; the idle start
  (all GPUs below 10 % use) is removed, so minute 0 is when training starts.
- **Energy:** the sum over GPUs of power × time, in kWh. This is GPU energy only (IT load); the solar step multiplies by
  PUE to add cooling and other building load.""")
    nav_buttons()

# ================================================================== 2 method
elif PG == 'Method and success rules':
    header("Method", "What we predict, how we test it, and the rules we set first",
           "Inputs come **only from the first 10 minutes**. The target is the **energy still to come after minute 10**. "
           "Every model, baseline and tuning step uses **training jobs only**, and each job sits in exactly one test fold.")
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Inputs (first 10 minutes)")
        md('<div class="card"><p>Mean, spread, lowest, highest and trend of job power; power per GPU; GPU and memory '
           'use; memory used (mean and peak); temperature and its rise; number of GPUs. Optionally six yes/no flags for '
           'the model family (Q2).</p></div>')
        st.subheader("Baselines")
        md('<div class="card"><p><b>Family average:</b> mean energy of training jobs of the same family.<br>'
           '<b>Early-power rule:</b> mean power in the first 10 minutes × median remaining time of training jobs.<br>'
           '<b>Global median:</b> median energy of all training jobs.</p></div>')
    with c2:
        st.subheader("Models")
        md('<div class="card"><p><b>Ridge regression, Random Forest, XGBoost and a small neural network (MLP).</b> '
           'Each gets the same 20 random-search tuning trials, scored by 3-fold cross-validation inside the training '
           'jobs, and is run with 5 seeds. We report the mean ± SD over seeds.</p></div>')
        st.subheader("Two tests")
        md('<div class="card"><p><b>Test A, unseen jobs:</b> 5 folds, each job in one fold, families balanced.<br>'
           '<b>Test B, unseen families:</b> leave one family out (6 folds); the family flags are switched off, '
           'because the family of a new kind of job is unknown.</p></div>')
    st.subheader("Success rules, written before the final runs")
    for h, t in [("H1 · Prediction", "In Test A the best ML model has a MAPE at least <b>20 % lower</b> than the best "
                  "baseline <b>and</b> the 95 % interval of its MAE difference from that baseline is entirely below zero "
                  "(percentile bootstrap over jobs, 1,000 resamples). One part only = partly supported."),
                 ("H2 · Family label", "Family flags lower the best ML model's MAPE by at least <b>10 %</b> in Test A, and "
                  "give less than 10 % gain in Test B. Both parts needed."),
                 ("H3 · Planning", "The best ML model keeps the fleet PV size within <b>±5 %</b> in at least <b>95 %</b> "
                  "of 100 simulations in Test A, and the ranking of models by PV error follows |Bias| more than MAE.")]:
        md(f'<div class="rule"><b>{h}.</b> {t}</div>')
    st.subheader("Rules for H4 to H7, written before running them")
    for h, t in [("H4 · Error source", "Run time is the main source of error if giving the early-power rule the true run "
                  "time lowers its MAPE by at least <b>50 %</b> and giving it the true later power lowers it by less "
                  "than <b>20 %</b>."),
                 ("H5 · Scheduler information", "Adding the requested time limit and queue wait lowers the best "
                  "ML model's MAPE by at least <b>20 %</b> on unseen jobs, with the bootstrap interval of the MAE "
                  "difference entirely below zero."),
                 ("H6 · Fleet size", "The best ML model reaches ±5 % in 95 % of simulations at a <b>smaller fleet</b> "
                  "(jobs per day) than the best baseline."),
                 ("H7 · More data", "With all labelled jobs instead of 600, the best ML model has a MAPE at least "
                  "<b>20 %</b> lower than the best baseline, and the bootstrap interval of the MAE difference lies "
                  "entirely below zero.")]:
        md(f'<div class="rule"><b>{h}.</b> {t}</div>')
    explain("""
**Metrics.** MAE in kWh; MAPE in %, the mean of |predicted − true| / true; Bias in %, (total predicted − total true) /
total true. MAPE describes single jobs, Bias describes the total, and the total is what sets the solar size.

**Why calibration.** Models trained on log(energy) give answers that are too low on average once converted back to
kWh. Each ML model is multiplied by one factor so that its predicted total for the training jobs equals their true
total (estimated by cross-validation inside the training jobs). This choice was fixed after a pilot on 58 earlier jobs
and before the final runs. The uncalibrated versions are also reported.

**Fleet solar simulation.** 200 jobs a day drawn from the test predictions, for 30 days; daily energy × PUE 1.4
(also 1.2 and 1.6); PV size = daily energy ÷ (peak sun hours × 0.8). The same days are sized with the true energy, and
the difference is the PV sizing error. Repeated 100 times for each model.""")
    nav_buttons()

# ================================================================== 3 Q1
elif PG == 'Q1 Job energy':
    header("Q1 · Prediction", "Can ML predict a job's energy better than simple rules?",
           f"**H1: {H1['verdict']}.** {Q1_TEXT}")
    scheme = st.radio("Test", SCHEMES, format_func=lambda s: SCHEME_NAME[s], horizontal=True)
    show_uncal = st.toggle("Also show the uncalibrated ML models", value=False)
    models = BASELINES + ML + ([f"{m}_uncal" for m in ML] if show_uncal else [])
    s = summary[(summary.scheme == scheme) & (summary.features == "base") & summary.model.isin(models)].copy()
    s = s.sort_values("MAPE_pct_mean")
    c1, c2 = st.columns([1.1, 1])
    with c1:
        fig = go.Figure(go.Bar(
            y=[nm(m) for m in s.model], x=s.MAPE_pct_mean, orientation="h",
            error_x=dict(type="data", array=s.MAPE_pct_std.fillna(0), color=INK2, thickness=1.2),
            marker_color=[COLOR.get(m.replace("_uncal", ""), GRAY) for m in s.model],
            marker_pattern_shape=["/" if m.endswith("_uncal") else "" for m in s.model],
            hovertemplate="%{y}: %{x:.1f} %<extra></extra>"))
        fig.update_yaxes(autorange="reversed")
        fig.update_xaxes(title="MAPE (%), lower is better")
        st.plotly_chart(style(fig, 70 + 38 * len(s), legend=False).update_layout(title=f"Error per job, {SCHEME_SHORT[scheme]}"),
                        width="stretch")
    with c2:
        t = pd.DataFrame({"Model": [nm(m) for m in s.model],
                          "MAE (kWh)": [pm(a, b, "{:.3f}") for a, b in zip(s.MAE_kwh_mean, s.MAE_kwh_std)],
                          "MAPE (%)": [pm(a, b) for a, b in zip(s.MAPE_pct_mean, s.MAPE_pct_std)],
                          "Bias (%)": [pm(a, b) for a, b in zip(s.Bias_pct_mean, s.Bias_pct_std)]})
        st.dataframe(t, hide_index=True, width="stretch", height=36 * (len(t) + 1) + 4)
        md('<div class="small">Mean ± SD over 5 seeds. In Test A the folds change with the seed, so the baselines vary slightly too; in Test B the folds are fixed.</div>')
    st.subheader(f"Is the gain real? Difference in MAE from the best baseline ({nm(BEST_BASE[scheme])})")
    bb = boot[(boot.scheme == scheme) & (boot.features == "base") & boot.model.isin(ML + BASELINES)
              & (boot.model != BEST_BASE[scheme])].copy()
    bb = bb.sort_values("MAE_diff_kwh")
    fig = go.Figure()
    for _, r in bb.iterrows():
        sig = r.ci_high < 0
        fig.add_trace(go.Scatter(x=[r.ci_low, r.ci_high], y=[nm(r.model)] * 2, mode="lines",
                                 line=dict(color=COLOR.get(r.model, GRAY), width=3), showlegend=False, hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=[r.MAE_diff_kwh], y=[nm(r.model)], mode="markers",
                                 marker=dict(size=11, color=COLOR.get(r.model, GRAY), line=dict(color="#fff", width=2)),
                                 showlegend=False,
                                 hovertemplate=f"{nm(r.model)}: {r.MAE_diff_kwh:+.3f} kWh "
                                               f"[{r.ci_low:+.3f}, {r.ci_high:+.3f}]"
                                               f"{' (entirely below 0)' if sig else ''}<extra></extra>"))
    fig.add_vline(x=0, line=dict(color=INK2, dash="dash"))
    fig.update_xaxes(title="MAE difference, kWh (left of 0 = better than the baseline)")
    st.plotly_chart(style(fig, 60 + 45 * len(bb), legend=False), width="stretch")
    md('<div class="small">Dot: difference in MAE over all jobs. Line: 95 % interval from a percentile bootstrap over jobs '
       '(1,000 resamples). A line entirely left of zero means the model is reliably better than the baseline.</div>')
    st.subheader("Error by family")
    f = fam_mape[(fam_mape.scheme == scheme) & (fam_mape.features == "base") & fam_mape.model.isin(BASELINES + ML)]
    pv = f.pivot_table(index="model", columns="family", values="MAPE_pct").reindex(BASELINES + ML)
    fig = go.Figure(go.Heatmap(z=pv.values, x=[FAMILY_NAME[c] for c in pv.columns], y=[nm(m) for m in pv.index],
                               colorscale=[[i / (len(SEQ_BLUES) - 1), c] for i, c in enumerate(SEQ_BLUES)],
                               text=np.round(pv.values, 0), texttemplate="%{text:.0f}", textfont=dict(size=12),
                               hovertemplate="%{y} · %{x}: %{z:.1f} %<extra></extra>",
                               colorbar=dict(title="MAPE %", thickness=12)))
    fig.update_yaxes(autorange="reversed")
    st.plotly_chart(style(fig, 360, legend=False), width="stretch")
    explain("""
**Reading MAPE.** A MAPE of 50 % means a typical prediction is off by half of the job's true remaining energy. MAPE is
large for short jobs, where a small error in kWh is a large share of a small number.

**Reading Bias.** Bias near 0 % means over- and under-predictions cancel out over all jobs. This is what matters most
for sizing a shared solar system.

**Calibration trade-off.** The uncalibrated models usually have a lower MAPE but a clearly negative Bias, because
converting a log prediction back to kWh pulls it low. We use the calibrated models as the main result.""")
    nav_buttons()

# ================================================================== H4 error sources
elif PG == "Why single jobs are hard":
    header("H4 · Error source", "Why is one job's energy hard to predict?",
           f"**H4: {H4['verdict']}.** {Q4_TEXT} The energy of a job is its power × its run time, and the run time is the "
           "unknown part.")
    e = load("h4_error_sources.csv")
    lab = {"early_power_rule": "Early-power rule (real case)", "known_power": "…if the later power were known",
           "known_run_time": "…if the run time were known"}
    e = e.set_index("method").loc[["early_power_rule", "known_power", "known_run_time"]]
    c1, c2 = st.columns([1.2, 1])
    with c1:
        fig = go.Figure(go.Bar(y=[lab[m] for m in e.index], x=e.MAPE_pct, orientation="h",
                               marker_color=[NAVY, "#9dc8f7", AQUA], text=[f"{v:.1f} %" for v in e.MAPE_pct],
                               textposition="outside", cliponaxis=False, hovertemplate="%{y}: %{x:.1f} %<extra></extra>"))
        fig.update_yaxes(autorange="reversed")
        fig.update_xaxes(title="MAPE on remaining energy (%), Test A", range=[0, e.MAPE_pct.max() * 1.2])
        st.plotly_chart(style(fig, 300, legend=False).update_layout(title="Error of the early-power rule"), width="stretch")
    with c2:
        sp = load("h4_power_and_time_spread.csv", index_col=0)
        kpis([(f"{sp.loc['50%', 'early_vs_later_power_ratio']:.2f}", "first-10-min power ÷ later power (median)"),
              (f"{sp.loc['10%', 'run_time_vs_family_median_ratio']:.2f}–{sp.loc['90%', 'run_time_vs_family_median_ratio']:.1f}×",
               "run time ÷ family median (10th–90th percentile)")])
        st.write("")
        md('<div class="small">Power after minute 10 is almost the same as in the first 10 minutes, so it is easy to '
           'predict. Run time is set by the user (number of epochs, data size) and varies by a factor of ten even within '
           'one model family, so the first minutes cannot reveal it.</div>')
    explain("""
**How we tested it.** We gave the early-power rule one true value at a time, on the same Test A folds and 5 seeds:
the true remaining run time (with the mean power of the first 10 minutes), or the true mean remaining power (with the
median run time of the family). The rule for H4 was written before running it: run time is the main source of error if
knowing it lowers the MAPE by at least 50 % and knowing the power lowers it by less than 20 %.

**What it means.** The large per-job error is a limit of the information, not of the models. The scheduler already
knows one piece of run-time information, the time limit the user requests, which we test next.""")
    nav_buttons()

# ================================================================== H5 scheduler information
elif PG == "Scheduler information":
    header("H5 · Scheduler information", "Does the scheduler already know the run time?",
           f"**H5: {H5['verdict']}.** {Q5_TEXT}")
    t5 = load("h5_scheduler_info.csv").set_index("model").reindex(ML)
    c1, c2 = st.columns([1.2, 1])
    with c1:
        fig = go.Figure()
        lab = [nm(m).replace("Neural network (MLP)", "MLP") for m in t5.index]
        fig.add_trace(go.Bar(x=lab, y=t5.MAPE_without, name="First 10 minutes only", marker_color="#9dc8f7"))
        fig.add_trace(go.Bar(x=lab, y=t5.MAPE_with, name="+ time limit and queue wait", marker_color=NAVY))
        fig.update_layout(barmode="group", bargap=0.3, bargroupgap=0.08)
        fig.update_yaxes(title="MAPE (%), Test A")
        st.plotly_chart(style(fig, 380), width="stretch")
    with c2:
        tl = H5["time_limit_values"]
        kpis([(f"{tl.get('4294967295', 0)}", "jobs with no time limit"), (f"{tl.get('525600', 0)}", "jobs with a 1-year limit")])
        st.write("")
        kpis([(f"{H5['n_users']}", "user accounts"), (f"{H5['n_array_jobs']}", "job array for all 600 jobs")])
        st.write("")
        md('<div class="small">The labelled jobs were run as one controlled campaign, and no realistic time limit was '
           'set, so this field cannot tell the models anything about run time.</div>')
    st.dataframe(pd.DataFrame({"Model": [nm(m) for m in t5.index], "MAPE without (%)": t5.MAPE_without.round(1),
                               "MAPE with (%)": t5.MAPE_with.round(1), "Gain (%)": t5.MAPE_gain_pct.round(1),
                               "ΔMAE 95 % interval (kWh)": [f"{a:+.3f} to {b:+.3f}" for a, b in zip(t5.ci_low, t5.ci_high)]}),
                 hide_index=True, width="stretch")
    explain("""
**Why we tested it.** H4 showed that run time is the missing piece. A scheduler knows two things before a job starts:
the time limit the user asks for and how long the job waited in the queue. Both were added to the first-10-minute
features, with the same models, tuning and 5 seeds.

**What it means.** The result is negative, but useful for other researchers: in this dataset the time-limit field is
empty, so studies that hope to use it will need data from a cluster where users state realistic limits, or the planned
number of epochs.""")
    nav_buttons()

# ================================================================== H7 more data
elif PG == "More data":
    lc = load("learning_curve_xgb.csv")
    if not H7:
        header("H7 · More data", "Would more jobs lower the error?",
               "A learning curve on the 600 jobs shows the per-job error still falling as training jobs are added. The run "
               "with all labelled jobs is not finished yet.")
    else:
        header("H7 · More data", "Would more jobs lower the error?", f"**H7: {H7['verdict']}.** {Q7_TEXT}")
    c1, c2 = st.columns([1.1, 1])
    with c1:
        fig = go.Figure(go.Scatter(x=lc.n_train, y=lc.MAPE, mode="lines+markers", line=dict(color=ORANGE, width=2.5),
                                   marker=dict(size=9), name="XGBoost, 600-job study",
                                   hovertemplate="%{x:.0f} training jobs: %{y:.1f} %<extra></extra>"))
        if H7:
            fig.add_trace(go.Scatter(x=[H7["n_jobs"] * 0.8], y=[H7["MAPE_best_ml"]], mode="markers",
                                     marker=dict(size=13, color=NAVY, symbol="diamond"), name=f"{nm(H7['best_ml'])}, all jobs",
                                     hovertemplate="%{x:.0f} training jobs: %{y:.1f} %<extra></extra>"))
        fig.update_xaxes(type="log", title="Training jobs (log scale)", tickvals=[100, 200, 500, 1000, 2500])
        fig.update_yaxes(title="MAPE (%), Test A", rangemode="tozero")
        st.plotly_chart(style(fig, 380).update_layout(title="Error per job against the number of training jobs"), width="stretch")
    with c2:
        if H7:
            kpis([(f"{H7['n_jobs']:,}", "jobs used"), (f"{H7['MAPE_best_ml']:.1f} %", f"MAPE, {nm(H7['best_ml'])}")])
            st.write("")
            p7 = load("h7_predictions_seed_mean.csv")
            p7 = p7[p7.scheme == A].assign(ape=lambda d: (d.pred - d.true).abs() / d.true * 100)
            F7 = p7.groupby(["model", "family"]).ape.mean()
            kpis([(f"{H7['MAPE_best_baseline']:.1f} %", f"MAPE, {nm(H7['best_baseline'])}"),
                  (f"{F7.loc[H7['best_ml']].mean():.1f} %", f"{nm(H7['best_ml'])}, each family weighted equally")])
        md('<div class="small">Each point of the curve trains XGBoost on part of the training jobs of every fold (2 seeds). '
           'The rule for H7 was written before the run with all jobs.</div>')
    if H7:
        h = load("h7_summary.csv")
        h = h[h.scheme == A].sort_values("MAPE_pct_mean")
        h = h[h.model.isin(BASELINES + ML)]
        st.dataframe(pd.DataFrame({"Method": h.model.map(nm), "MAE (kWh)": [pm(a, b, "{:.3f}") for a, b in zip(h.MAE_kwh_mean, h.MAE_kwh_std)],
                                   "MAPE (%)": [pm(a, b) for a, b in zip(h.MAPE_pct_mean, h.MAPE_pct_std)],
                                   "Bias (%)": [pm(a, b) for a, b in zip(h.Bias_pct_mean, h.Bias_pct_std)]}),
                     hide_index=True, width="stretch")
        st.subheader("Error by family: 600 jobs against all jobs")
        F6 = fam_mape[(fam_mape.scheme == A) & (fam_mape.features == "base")].set_index(["model", "family"]).MAPE_pct
        bm_, bb_ = H7["best_ml"], H7["best_baseline"]
        ft = pd.DataFrame({"Family": [FAMILY_NAME[f] for f in FAMILY_NAME],
                           f"{nm(bb_)}, 600 jobs (%)": [F6.loc[(bb_, f)] for f in FAMILY_NAME],
                           f"{nm(bm_)}, 600 jobs (%)": [F6.loc[(bm_, f)] for f in FAMILY_NAME],
                           f"{nm(bb_)}, all jobs (%)": [F7.loc[(bb_, f)] for f in FAMILY_NAME],
                           f"{nm(bm_)}, all jobs (%)": [F7.loc[(bm_, f)] for f in FAMILY_NAME]})
        ft.loc[len(ft)] = ["Families equal"] + [ft[c].mean() for c in ft.columns[1:]]
        st.dataframe(ft.round(1), hide_index=True, width="stretch")
        md('<div class="small">MAPE per family from each job\'s prediction averaged over the 5 seeds. The overall MAPE '
           'hardly moved because the larger set is dominated by U-Net, the hardest family; within families, and with '
           'families weighted equally, the error fell. For BERT and DistilBERT the simple rule stays better.</div>')
        ns7 = load("h7_n_star.csv").set_index(["scheme", "model"]).n_star
        st.write("")
        kpis([(f"{h.set_index('model').loc[bb_, 'Bias_pct_mean']:+.1f} %", f"total bias, {nm(bb_)}"),
              (f"{h.set_index('model').loc[bm_, 'Bias_pct_mean']:+.1f} %", f"total bias, {nm(bm_)}"),
              (f"{int(ns7[(A, bm_)])}", f"jobs/day for reliable PV, {nm(bm_)}"),
              ("never" if pd.isna(ns7[(A, bb_)]) else f"{int(ns7[(A, bb_)])}", f"jobs/day for reliable PV, {nm(bb_)}")])
        st.write("")
        jpf = H7["jobs_per_family"]
        md('<div class="small">Jobs per family: ' + ", ".join(f"{FAMILY_NAME[k]} {v:,}" for k, v in jpf.items()) + '.</div>')
    nav_buttons()

# ================================================================== 4 early curve
elif PG == 'How early can we predict?':
    header("Early prediction", "How many minutes do we need to watch?",
           "We repeated the best ML model and the baselines with **5, 10, 20 and 30 minutes** of data. Here the error is "
           "measured on the **total** energy of the job (the watched minutes are known exactly).")
    scheme = st.radio("Test", SCHEMES, format_func=lambda s: SCHEME_NAME[s], horizontal=True)
    cv = curve[curve.scheme == scheme]
    fig = go.Figure()
    for m in cv.model.unique():
        x = cv[cv.model == m].sort_values("k_minutes")
        fig.add_trace(go.Scatter(x=x.k_minutes, y=x.MAPE_total_pct, name=nm(m), mode="lines+markers",
                                 line=dict(color=COLOR.get(m, GRAY), width=2.5), marker=dict(size=9),
                                 hovertemplate=f"{nm(m)}: %{{y:.1f}} % after %{{x}} min<extra></extra>"))
    fig.update_xaxes(title="Minutes watched", tickvals=[5, 10, 20, 30])
    fig.update_yaxes(title="MAPE on total energy (%)", rangemode="tozero")
    st.plotly_chart(style(fig, 420), width="stretch")
    t = cv.pivot_table(index="model", columns="k_minutes", values="MAPE_total_pct").round(1)
    t.index = [nm(m) for m in t.index]
    t.columns = [f"{c} min" for c in t.columns]
    st.dataframe(t, width="stretch")
    md('<div class="small">Best ML model of the main run, 3 seeds per point. Longer watching also leaves less energy to '
       'predict, so part of the drop comes for free.</div>')
    nav_buttons()

# ================================================================== 5 Q2
elif PG == 'Q2 Family label':
    header("Q2 · Workload knowledge", "Does telling the model the AI family help?",
           f"**H2: {H2['verdict']}.** {Q2_TEXT}")
    rows = []
    for scheme in SCHEMES:
        for m in ML:
            a, b = srow(scheme, m, "base"), srow(scheme, m, "base+family")
            if a is not None and b is not None:
                rows.append({"scheme": scheme, "model": m, "without": a.MAPE_pct_mean, "with": b.MAPE_pct_mean,
                             "change": (b.MAPE_pct_mean - a.MAPE_pct_mean) / a.MAPE_pct_mean * 100})
    r = pd.DataFrame(rows)
    c = st.columns(2)
    for col, scheme in zip(c, SCHEMES):
        x = r[r.scheme == scheme]
        fig = go.Figure()
        lab = [nm(m).replace("Neural network (MLP)", "MLP") for m in x.model]
        fig.add_trace(go.Bar(x=lab, y=x.without, name="Without family flags", marker_color="#9dc8f7"))
        fig.add_trace(go.Bar(x=lab, y=x["with"], name="With family flags", marker_color=NAVY))
        fig.update_layout(barmode="group", bargap=0.3, bargroupgap=0.08)
        fig.update_yaxes(title="MAPE (%)")
        col.plotly_chart(style(fig, 380).update_layout(title=SCHEME_NAME[scheme]), width="stretch")
    t = r.copy()
    t["Test"] = t.scheme.map(SCHEME_SHORT)
    t["Model"] = t.model.map(nm)
    t = t[["Test", "Model", "without", "with", "change"]].rename(
        columns={"without": "MAPE without (%)", "with": "MAPE with (%)", "change": "Change (%, negative = better)"})
    st.dataframe(t.round(1), hide_index=True, width="stretch")
    explain("""
In Test A the family of a new job is known, so the flags could help. In Test B the family is new, so all flags are
zero and they cannot carry information; any change there comes from the model fitting the flags differently during
training. The power and memory readings of the first 10 minutes already say a lot about the family, which is why the
flags add little on their own.""")
    nav_buttons()

# ================================================================== 6 Q3
elif PG == 'Q3 Solar planning':
    header("Q3 · Planning", "How wrong would the solar PV size be?",
           f"**H3: {H3['verdict']}.** {Q3_TEXT}")
    scheme = st.radio("Test", SCHEMES, format_func=lambda s: SCHEME_NAME[s], horizontal=True)
    models = BASELINES + ML
    sm = sims[(sims.scheme == scheme) & (sims.features == "base") & sims.model.isin(models)]
    fig = go.Figure()
    for m in models:
        x = sm[sm.model == m]
        fig.add_trace(go.Box(x=x.pv_err_pct, name=nm(m), marker_color=COLOR[m], boxpoints=False, line=dict(width=1.5),
                             hovertemplate=f"{nm(m)}<extra></extra>"))
    fig.add_vrect(x0=-5, x1=5, fillcolor="#e6f6ea", opacity=0.5, line_width=0, layer="below")
    fig.add_vline(x=0, line=dict(color=INK2, dash="dash"))
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(title="PV sizing error (%), green band = within ±5 %")
    st.plotly_chart(style(fig, 420, legend=False).update_layout(title="Fleet PV sizing error over 100 simulations"),
                    width="stretch")
    so = solar[(solar.scheme == scheme) & (solar.features == "base") & solar.model.isin(models)].copy()
    so["order"] = so.model.map({m: i for i, m in enumerate(models)})
    so = so.sort_values("order")
    t = pd.DataFrame({"Model": so.model.map(nm), "Mean PV error (%)": so.pv_err_mean.round(1),
                      "95 % range (%)": [f"{a:+.1f} to {b:+.1f}" for a, b in zip(so.pv_err_p2_5, so.pv_err_p97_5)],
                      "Within ±5 % (% of sims)": so.within_5pct.round(0),
                      "Bias (%)": so.Bias_pct_mean.round(1), "MAPE (%)": so.MAPE_pct_mean.round(1)})
    st.dataframe(t, hide_index=True, width="stretch")
    st.subheader("What size of system, and how far off?")
    c1, c2, c3 = st.columns(3)
    pue = c1.select_slider("PUE (cooling and building overhead)", [1.2, 1.4, 1.6], value=1.4)
    basis = c2.radio("Sunshine used for sizing", ["annual_mean", "lowest_month"], horizontal=True,
                     format_func=lambda s: "Yearly average" if s == "annual_mean" else "Darkest month")
    model = c3.selectbox("Model", models, index=models.index(BEST_ML[A]) if BEST_ML[A] in models else 0, format_func=nm)
    r = so[so.model == model].iloc[0]
    k = st.columns(len(SITES) * 2)
    for i, site in enumerate(SITES):
        true = r[f"kwp_true_{site}_{basis}_pue{pue}"]
        err = r[f"kwp_abs_err_{site}_{basis}_pue{pue}"]
        k[2 * i].markdown(f'<div class="kpi"><div class="v">{true:,.0f} kWp</div><div class="l">PV needed, '
                          f'{SITE_NAME[site]}</div></div>', unsafe_allow_html=True)
        k[2 * i + 1].markdown(f'<div class="kpi"><div class="v">{err:,.1f} kWp</div><div class="l">mean sizing error with '
                              f'{nm(model)}</div></div>', unsafe_allow_html=True)
    st.write("")
    fig = go.Figure()
    for site, colr in zip(SITES, [BLUE, ORANGE]):
        fig.add_trace(go.Bar(x=["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"],
                             y=PSH[site]["monthly"], name=SITE_NAME[site], marker_color=colr))
    fig.update_layout(barmode="group", bargap=0.25, bargroupgap=0.06)
    fig.update_yaxes(title="Peak sun hours per day")
    st.plotly_chart(style(fig, 340).update_layout(title="Sunshine by month, 2021"), width="stretch")
    hc = h3c[h3c.scheme == scheme].iloc[0]
    md(f'<div class="small">Across models, |PV error| has a Spearman correlation of <b>{hc.spearman_abs_pv_err_vs_abs_bias:.2f}</b> '
       f'with |Bias| and <b>{hc.spearman_abs_pv_err_vs_MAE:.2f}</b> with MAE. The percentage error is the same at every '
       'site and PUE, because both scale the predicted and the true energy equally; only the size in kWp changes.</div>')
    nav_buttons()

# ================================================================== H6 fleet size
elif PG == "Fleet size":
    header("H6 · Fleet size", "How many jobs a day before the errors cancel?",
           f"**H6: {H6['verdict']}.** {Q6_TEXT} A better prediction lets a **smaller** data center plan its solar "
           "reliably.")
    fl = load("h6_fleet_size.csv")
    show = ["early_power_rule", "family_average", "ridge", "random_forest", "xgboost", "mlp"]
    fig = go.Figure()
    for m in show:
        x = fl[fl.model == m].sort_values("jobs_per_day")
        fig.add_trace(go.Scatter(x=x.jobs_per_day, y=x.within_5pct, name=nm(m), mode="lines+markers",
                                 line=dict(color=COLOR[m], width=2.5, dash="dot" if m in BASELINES else "solid"),
                                 marker=dict(size=8), hovertemplate=f"{nm(m)}: %{{y:.0f}} % at %{{x}} jobs/day<extra></extra>"))
    fig.add_hline(y=95, line=dict(color=INK2, dash="dash"), annotation_text="95 % target", annotation_position="bottom right")
    fig.update_xaxes(type="log", title="Jobs per day (log scale)", tickvals=sorted(fl.jobs_per_day.unique()))
    fig.update_yaxes(title="Simulations within ±5 % (%)", range=[0, 102])
    st.plotly_chart(style(fig, 440).update_layout(title="Share of 100 simulations with the PV size within ±5 %, Test A"),
                    width="stretch")
    ns = load("h6_n_star.csv").set_index("model")
    kpis([(f"{int(ns.loc[m, 'n_star'])}" if not pd.isna(ns.loc[m, "n_star"]) else "> 200", f"jobs/day needed, {nm(m)}")
          for m in ["xgboost", "ridge", "early_power_rule", "family_average"]])
    st.write("")
    md('<div class="small">Dotted lines: baselines. The uncalibrated models never reach the target at any size, because '
       'their bias does not cancel.</div>')
    explain("""
**Why this matters.** With 200 jobs a day almost any calibrated method sizes PV well, because per-job errors cancel and
only the bias is left; that part follows from the sizing formula. With fewer jobs, the errors of single jobs do not
cancel, and a more accurate model is needed. The fleet size at which a method becomes reliable is therefore a direct
measure of how much a better prediction is worth for planning.

**How we tested it.** Same Test A predictions, 30 days, 100 repeats, for 1 to 200 jobs a day. N* is the smallest fleet
size from which at least 95 % of the simulations stay within ±5 %. The rule, written before running it: H6 is
supported if the best ML model has a smaller N* than the best baseline.""")
    nav_buttons()

# ================================================================== 7 outlier
elif PG == 'Unusual job':
    header("Unusual job", "A VGG job that behaves unlike its family",
           "Job **45939532464390** (VGG) was the hardest case in our earlier work. We keep it in the data and show how "
           "each method handles it.")
    o = outl[outl.features == "base"] if "features" in outl else outl
    if len(o) == 0:
        st.info("This job is not in the current data set.")
    else:
        jr = jobs[jobs.job == OUTLIER]
        if len(jr):
            jr = jr.iloc[0]
            kpis([(f"{jr.n_gpus:.0f}", "GPUs"), (f"{jr.minutes:.0f} min", "length after the idle start"),
                  (f"{jr.energy_kwh:.2f} kWh", "measured energy"), (f"{jr.mean_power_w:.0f} W", "mean job power")])
            st.write("")
        scheme = st.radio("Test", SCHEMES, format_func=lambda s: SCHEME_NAME[s], horizontal=True)
        x = o[(o.scheme == scheme) & o.model.isin(BASELINES + ML)].copy()
        x["order"] = x.model.map({m: i for i, m in enumerate(BASELINES + ML)})
        x = x.sort_values("order")
        fig = go.Figure(go.Bar(y=x.model.map(nm), x=x.error_pct, orientation="h",
                               marker_color=[COLOR[m] for m in x.model],
                               text=[f"{v:+.0f} %" for v in x.error_pct], textposition="outside",
                               hovertemplate="%{y}: %{x:+.1f} %<extra></extra>"))
        fig.add_vline(x=0, line=dict(color=INK2))
        fig.update_yaxes(autorange="reversed")
        fig.update_xaxes(title="Prediction error on remaining energy (%)")
        st.plotly_chart(style(fig, 380, legend=False), width="stretch")
        md('<div class="small">Negative = the method expected a smaller job than it turned out to be.</div>')
    nav_buttons()

# ================================================================== 8 explorer
elif PG == 'Job explorer':
    header("Job explorer", "Predicted against measured energy, job by job",
           "Each dot is one job, predicted when it was in the test fold (mean over 5 seeds). Dots on the diagonal are "
           "perfect predictions.")
    c1, c2, c3 = st.columns(3)
    scheme = c1.selectbox("Test", SCHEMES, format_func=lambda s: SCHEME_NAME[s])
    model = c2.selectbox("Model", BASELINES + ML, index=(BASELINES + ML).index(BEST_ML[scheme]), format_func=nm)
    fams = c3.multiselect("Families", list(FAMILY_NAME), default=list(FAMILY_NAME), format_func=FAMILY_NAME.get)
    x = preds[(preds.scheme == scheme) & (preds.model == model) & (preds.features == "base") & preds.family.isin(fams)]
    fig = go.Figure()
    fam_colors = dict(zip(FAMILY_NAME, [BLUE, "#6aabf1", ORANGE, AQUA, VIOLET, MAGENTA]))
    for f in fams:
        y = x[x.family == f]
        fig.add_trace(go.Scatter(x=y.true, y=y.pred, mode="markers", name=FAMILY_NAME[f],
                                 marker=dict(size=8, color=fam_colors[f], line=dict(color="#fff", width=1), opacity=.85),
                                 customdata=y.job, hovertemplate="job %{customdata}<br>true %{x:.2f} kWh · predicted %{y:.2f} kWh<extra></extra>"))
    if len(x):
        lo, hi = max(min(x.true.min(), x.pred.min()), 1e-2), max(x.true.max(), x.pred.max())
        fig.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines", line=dict(color=INK2, dash="dash"),
                                 showlegend=False, hoverinfo="skip"))
    fig.update_xaxes(type="log", dtick=1, title="Measured remaining energy (kWh)")
    fig.update_yaxes(type="log", dtick=1, title="Predicted remaining energy (kWh)")
    st.plotly_chart(style(fig, 520), width="stretch")
    if len(x):
        e = x.pred - x.true
        kpis([(f"{e.abs().mean():.3f} kWh", "MAE"), (f"{(e.abs() / x.true).mean() * 100:.1f} %", "MAPE"),
              (f"{e.sum() / x.true.sum() * 100:+.1f} %", "Bias"), (f"{len(x)}", "jobs shown")])
        md('<div class="small">These scores use each job\'s prediction averaged over the 5 seeds, so they differ slightly '
           'from the Q1 table, which averages the scores of the 5 seeds.</div>')
        st.write("")
        t = x.assign(Family=x.family.map(FAMILY_NAME), err=(e / x.true * 100))[["job", "Family", "true", "pred", "err"]]
        t.columns = ["Job", "Family", "Measured (kWh)", "Predicted (kWh)", "Error (%)"]
        st.dataframe(t.sort_values("Error (%)", key=abs, ascending=False).round(3), hide_index=True,
                     width="stretch", height=300)
    nav_buttons()

# ================================================================== 9 short-term check
elif PG == 'Short-term check':
    header("Short-term check", "Our earlier question: power one minute and 15 minutes ahead",
           "Before this study we forecast GPU power a few minutes ahead on 58 jobs. A simple rule (\"next minute = this "
           "minute\") was very hard to beat, which is why we moved to predicting **the energy of the whole job**.")
    try:
        rep = load("repeated_cv.csv", OLD)
        old_boot = load("bootstrap_ci.csv", OLD)
        h15 = load("h15_summary.csv", OLD)
    except FileNotFoundError:
        st.info("The earlier result files are not in this copy of the app.")
    else:
        keep = {"persistence": "Persistence (next = now)", "ridge": "Ridge", "random_forest_delta": "Random Forest (change)",
                "xgb_delta_no_family": "XGBoost (change)"}
        g = rep[rep.model.isin(keep)].groupby(["scheme", "model"]).MAE.agg(["mean", "std"]).reset_index()
        t = g.pivot(index="model", columns="scheme", values="mean").reindex(list(keep))
        sd = g.pivot(index="model", columns="scheme", values="std").reindex(list(keep))
        out = pd.DataFrame({"Method": [keep[m] for m in t.index],
                            "1 min ahead, unseen jobs (W)": [pm(a, b, "{:.2f}") if b > 0 else f"{a:.2f}" for a, b in
                                                             zip(t["grouped_5fold_by_job"], sd["grouped_5fold_by_job"])],
                            "1 min ahead, unseen families (W)": [pm(a, b, "{:.2f}") if b > 0 else f"{a:.2f}" for a, b in
                                                                 zip(t["leave_one_family_out"], sd["leave_one_family_out"])]})
        st.dataframe(out, hide_index=True, width="stretch")
        rb = old_boot.set_index(["scheme", "model"])
        md('<div class="small">MAE, mean ± SD over 5 repeated runs with different fold seeds. Ridge on the next value and '
           'Ridge on the change from the current value are the same linear model written two ways (their MAE differs only '
           'in the third decimal), so we show one Ridge row. Ridge was lower than persistence, but the 95 % bootstrap '
           f'interval of the difference included zero ({rb.loc[("grouped_5fold_by_job", "ridge"), "diff_lo"]:+.2f} to '
           f'{rb.loc[("grouped_5fold_by_job", "ridge"), "diff_hi"]:+.2f} W on unseen jobs).</div>')
        st.write("")
        h = h15[h15.model.isin(["persistence", "ridge_delta", "lstm"])].copy()
        h["Method"] = h.model.map({"persistence": "Persistence", "ridge_delta": "Ridge", "lstm": "LSTM"})
        h["MAE"] = [pm(a, b, "{:.2f}") if not pd.isna(b) else f"{m:.2f}"
                    for m, a, b in zip(h.MAE, h.lstm_seed_MAE_mean, h.lstm_seed_MAE_sd)]
        h["Test"] = h.scheme.map({"grouped_5fold_by_job": "Unseen jobs", "leave_one_family_out": "Unseen families"})
        st.markdown("**15 minutes ahead**")
        st.dataframe(h.pivot(index="Method", columns="Test", values="MAE").reindex(["Persistence", "Ridge", "LSTM"])[["Unseen jobs", "Unseen families"]],
                     width="stretch")
        md('<div class="small">MAE in W. LSTM: mean ± SD over seeds. Persistence still had the lowest MAE at 15 minutes.</div>')
    nav_buttons()

# ================================================================== 10 conclusions
elif PG == 'Conclusions':
    header("Conclusions", "What we found")
    c = st.columns(3)
    for col, (q, h, txt) in zip(c, [("H1 · Prediction", H1, Q1_TEXT), ("H2 · Family label", H2, Q2_TEXT),
                                    ("H3 · Planning", H3, Q3_TEXT)]):
        col.markdown(f'<div class="answer"><div class="q">{q}</div><div class="a">{verdict_pill(h["verdict"])}</div>'
                     f'<p>{txt}</p></div>', unsafe_allow_html=True)
    if FU:
        st.write("")
        items = [("H4 · Error source", H4, Q4_TEXT), ("H5 · Scheduler information", H5, Q5_TEXT),
                 ("H6 · Fleet size", H6, Q6_TEXT)] + ([("H7 · More data", H7, Q7_TEXT)] if H7 else [])
        c = st.columns(len(items))
        for col, (q, h, txt) in zip(c, items):
            col.markdown(f'<div class="answer"><div class="q">{q}</div><div class="a">{verdict_pill(h["verdict"])}</div>'
                         f'<p>{txt}</p></div>', unsafe_allow_html=True)
    st.write("")
    st.subheader("Limits")
    cards([("One data center", "All jobs come from one MIT cluster with V100 GPUs; other hardware may behave differently."),
           ("GPU energy only", "CPU, storage and network are covered only through PUE, not measured per job."),
           ("Sizing, not operation", "We size PV from daily energy; batteries and hour-by-hour matching are left for future work.")])
    nav_buttons()
