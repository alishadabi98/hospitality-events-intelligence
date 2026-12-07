"""Build the narrative notebooks (run once; notebooks are then executed with nbconvert)."""
from pathlib import Path

import nbformat as nbf

NB = Path(__file__).resolve().parents[1] / "notebooks"
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
SETUP = code("""import sys, pathlib
sys.path.insert(0, str(pathlib.Path.cwd().parent / "src"))
import warnings; warnings.filterwarnings("ignore")
import pandas as pd, numpy as np, matplotlib.pyplot as plt
pd.set_option("display.float_format", lambda x: f"{x:,.3f}")
from hei.viz import style; style.apply()""")

eda = nbf.v4.new_notebook()
eda.cells = [
    md("""# 01 · Exploratory Data Analysis & Business KPIs
**BAHAR HOSPITALITY CENTER LLC — Hospitality & Events Intelligence**

Questions this notebook answers:
1. How do occupancy, ADR and RevPAR move through the year?
2. How large is the cancellation problem and what drives it?
3. Which distribution channels bring revenue, and at what cancellation risk?
4. What do the Events/MICE and E-learning lines look like? *(simulated data, see `src/hei/data/synthetic.py`)*"""),
    SETUP,
    md("## 1. Data loading & cleaning\nPublic *Hotel Booking Demand* dataset (Antonio, Almeida & Nunes, 2019): 119k bookings for a city hotel and a resort hotel, Jul 2015 – Aug 2017."),
    code("""from hei.data.bookings import load_raw, clean, LEAKY_COLUMNS
raw = load_raw(); df = clean(raw)
print(f"raw rows: {len(raw):,} -> clean rows: {len(df):,} (removed {len(raw)-len(df)} impossible records)")
df.head()"""),
    code("""(raw.isna().mean().sort_values(ascending=False).head(5)
   .rename("missing share").to_frame())"""),
    md("## 2. Headline KPIs"),
    code("""from hei.kpis import headline_kpis, monthly_kpis
headline_kpis(df).T"""),
    md("""> **Insight.** The City Hotel loses roughly **4 in 10 bookings** to cancellation. The room revenue attached to cancelled bookings is equal to ~75% of the revenue actually realised, so even a partial recovery (re-selling or overbooking intelligently) is material."""),
    md("## 3. Seasonality: occupancy, ADR and RevPAR\nThe dataset has no room inventory, so capacity is estimated as the 99th percentile of daily rooms sold (occupancy and RevPAR are therefore *estimates*)."),
    code("""m = monthly_kpis(df)
m.pivot_table(index="month", columns="hotel", values=["occupancy", "adr", "revpar"]).tail(12)"""),
    code("""from hei.viz import eda_figures as F
F.fig_monthly_kpis(m); F.fig_seasonality(df)
from IPython.display import Image, display
display(Image("../reports/figures/01_monthly_kpis.png")); display(Image("../reports/figures/02_seasonality.png"))"""),
    md("""> **Insight.** The Resort Hotel is a classic summer product: ADR roughly triples from winter to August. The City Hotel has flatter pricing but much higher cancellation, peaking in spring/summer. Pricing and overbooking policy should therefore differ by property and season."""),
    md("## 4. What drives cancellations?"),
    code("""F.fig_cancellation_drivers(df); display(Image("../reports/figures/03_cancellation_drivers.png"))"""),
    code("""df.groupby("deposit_type").agg(bookings=("is_canceled","size"), cancel_rate=("is_canceled","mean"),
                               avg_lead_time=("lead_time","mean"))"""),
    md("""> **Insight.** Cancellation risk rises steadily with lead time (≈10% for last-week bookings vs. ≈65% for 1-year-ahead bookings). The counter-intuitive *99% cancellation on non-refundable deposits* comes from group/agency blocks with very long lead times (mostly one market). It is a strong but **segment-specific** signal, so the model must not be read as "non-refundable rates cause cancellations"."""),
    md("## 5. Channels"),
    code("""F.fig_channels(df); display(Image("../reports/figures/04_channels.png"))"""),
    md("## 6. Events & exhibitions (simulated)\nGenerated with Yerevan seasonality, Armenian public holidays, the COVID-19 shock (2020–21) and post-2022 growth."),
    code("""ev = pd.read_csv("../data/synthetic/events.csv")
ev.groupby("year").agg(events=("event_id","size"), attendees=("actual_attendees","sum"),
                       revenue_usd=("revenue_usd","sum"), profit_usd=("profit_usd","sum"),
                       hotel_room_nights=("hotel_room_nights_generated","sum"))"""),
    code("""F.fig_events(ev); display(Image("../reports/figures/05_events_overview.png"))"""),
    md("""> **Insight.** Events are a feeder for the hotel business: every international conference or trade fair generates room nights. That makes the event calendar a natural **external regressor** for the demand-forecasting model in phase 2."""),
    md("## 7. E-learning (simulated)"),
    code("""enr = pd.read_csv("../data/synthetic/elearning_enrollments.csv")
courses = pd.read_csv("../data/synthetic/elearning_courses.csv")
F.fig_elearning(enr, courses); display(Image("../reports/figures/06_elearning_dropout.png"))
print(f"overall dropout rate: {enr.dropped_out.mean():.1%}")"""),
    md("""## Summary
| Area | Key finding | Action |
|---|---|---|
| Cancellations | 37% of bookings cancel; lead time, deposit type, market and agent dominate | Predict risk per booking → targeted overbooking & deposit policy (notebook 02) |
| Seasonality | Resort ADR ×3 in summer, City demand steadier | Season-specific pricing; demand forecast (phase 2) |
| Channels | Online TAs bring most revenue but cancel more | Channel-specific terms and direct-booking incentives |
| Events | Seasonal peaks in May–Jun and Sep–Oct; drive hotel room nights | Use event calendar as forecast input |
| E-learning | Long courses and self-paid learners drop out more | Early-warning dropout model (phase 3) |"""),
]

mdl = nbf.v4.new_notebook()
mdl.cells = [
    md("""# 02 · Booking Cancellation Prediction
**Goal:** predict, at booking time, the probability that a reservation will be cancelled, and turn that into an **overbooking decision** that maximises expected value.

Methodology highlights:
* **No target leakage:** columns only known after the outcome (`reservation_status`, `assigned_room_type`, `booking_changes`, `required_car_parking_spaces`) are excluded.
* **Temporal validation:** train on 2015-07 → 2016-06, tune on 2016-07 → 2016-12, test on **2017** arrivals (the future).
* **Baseline vs. gradient boosting**, calibration, **business-driven threshold**, **SHAP** explanations."""),
    SETUP,
    code("""from hei.data.bookings import load_bookings, LEAKY_COLUMNS
import hei.models.cancellation as C
df = load_bookings()
print("excluded (leaky):", LEAKY_COLUMNS)
print("features used:", len(C.FEATURES))"""),
    md("## 1. Train & evaluate\nThe full pipeline lives in `src/hei/models/cancellation.py`; running it trains both models, tunes LightGBM on the temporal validation window, refits on train+valid and evaluates on 2017."),
    code("""C.main()"""),
    code("""import json
res = json.load(open("../reports/metrics/cancellation_model.json"))
pd.DataFrame({k: res[k] for k in ["logistic_regression", "lightgbm@0.5", "lightgbm@business_threshold"]}).T"""),
    code("""pd.read_csv("../reports/metrics/cancellation_lgbm_grid.csv").head(6)"""),
    md("## 2. Performance & decision threshold"),
    code("""from IPython.display import Image, display
display(Image("../reports/figures/07_cancellation_model_eval.png")); display(Image("../reports/figures/08_calibration.png"))"""),
    md("""**Overbooking economics (assumptions, editable in code):** for every booking flagged as "will cancel", the hotel resells the room. If the guest really cancels, it recovers **60%** of the booking value; if the guest shows up, walking them costs **120%** of the booking value. The threshold that maximises net value on the 2017 hold-out is reported above."""),
    code("""print(json.dumps(res["business"], indent=2))"""),
    md("## 3. Why random splits are misleading"),
    code("""print(f"Random 75/25 split ROC-AUC : {res['naive_random_split_auc']:.3f}")
print(f"Temporal (2017) ROC-AUC    : {res['lightgbm@0.5']['roc_auc']:.3f}")"""),
    md("""> Many public notebooks on this dataset report ROC-AUC ≈ 0.95. A random split lets the model see bookings from the *same weeks and groups* it is tested on. On truly future bookings the honest number is lower. That gap is exactly what a hotel would experience in production."""),
    md("## 4. Explainability (SHAP)"),
    code("""display(Image("../reports/figures/09_shap_summary.png"))
pd.Series(res["top_features_mean_abs_shap"]).rename("mean |SHAP|").to_frame()"""),
    md("""**Reading the SHAP plot**
* `deposit_type` (non-refundable group blocks), `country` and `agent` capture *who* books: specific source markets and agencies carry systematically different risk.
* **More special requests → lower risk**: guests who personalise their stay intend to come.
* **Longer lead time → higher risk**, and previous cancellations are a strong red flag.
* Repeat guests with a clean history are the safest bookings.

**Recommended actions:** risk-based overbooking per arrival date; require deposits for high-risk long-lead bookings from high-risk agents; send reminder / upsell e-mails to medium-risk guests (a special request lowers their risk)."""),
]

for nb, name in [(eda, "01_eda_business_insights.ipynb"), (mdl, "02_cancellation_model.ipynb")]:
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nbf.write(nb, NB / name)
print("notebooks written")
