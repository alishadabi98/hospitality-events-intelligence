# Hospitality & Events Intelligence

**End-to-end Data Analytics, Data Science and Machine Learning for [BAHAR HOSPITALITY CENTER LLC](#about-the-company)**
Hotel bookings · Events, exhibitions & trade fairs · E-learning for hospitality personnel

![python](https://img.shields.io/badge/python-3.10%2B-blue) ![lightgbm](https://img.shields.io/badge/model-LightGBM-green) ![shap](https://img.shields.io/badge/explainability-SHAP-orange) ![license](https://img.shields.io/badge/license-MIT-lightgrey)

> **TL;DR.** A cancellation-risk model evaluated on *future* bookings (ROC-AUC **0.882** on 2017 arrivals) feeds an
> overbooking policy worth an estimated **€1.27M net** on the 2017 hold-out under explicit cost assumptions.
> The project covers KPI analytics (Occupancy, ADR, RevPAR), leakage-free modelling, business-driven
> thresholds and SHAP explanations, plus realistic simulated data for the Events/MICE and E-learning business lines.

---

## Table of contents
1. [Business context](#business-context)
2. [Data](#data)
3. [Key results](#key-results)
4. [Business insights](#business-insights)
5. [Cancellation model](#cancellation-model)
6. [Project structure](#project-structure)
7. [How to run](#how-to-run)
8. [Roadmap](#roadmap)
9. [About the company](#about-the-company)

## Business context
BAHAR HOSPITALITY CENTER LLC (Yerevan, Armenia, est. 2019) operates in three connected lines of business:

| Line | Business question | Analytics / ML answer |
|---|---|---|
| **Hospitality services** | Which bookings will cancel? How do demand and prices move? | KPI dashboard, cancellation model, demand forecast |
| **Events, exhibitions & trade fairs (MICE)** | Which events are profitable? How many hotel nights do they generate? | Event profitability analysis, event-driven demand |
| **E-learning for personnel** | Which learners are about to drop out? | Early-warning dropout model |

## Data
| Dataset | Rows | Source | Type |
|---|---|---|---|
| Hotel bookings (City + Resort hotel, 2015–2017) | 119,390 | Antonio, Almeida & Nunes (2019), *Hotel booking demand datasets*, Data in Brief 22 | **Real, public** |
| Events & exhibitions (2019–2025) | 665 events | `src/hei/data/synthetic.py` | **Simulated** |
| E-learning courses / learners / enrollments | 12 / 4,200 / 8,156 | `src/hei/data/synthetic.py` | **Simulated** |

> **Transparency note.** Operational records of the company are confidential, so the Events and E-learning data are
> **simulated** from documented assumptions: Yerevan's spring/autumn event seasons, Armenian public holidays,
> the COVID-19 shock (2020–21), post-2022 growth in international visitors, and a hidden, known dropout mechanism.
> Every assumption is a named parameter that can be replaced with real figures. All figures based on simulated data are labelled *(synthetic)*.

## Key results
| Metric (2017 hold-out, 40,619 bookings) | Logistic regression | **LightGBM** |
|---|---|---|
| ROC-AUC | 0.857 | **0.882** |
| PR-AUC | 0.814 | **0.837** |
| Brier score (lower is better) | 0.153 | **0.143** |
| F1 @ business threshold | – | **0.697** |

| Headline KPI (2015–2017) | City Hotel | Resort Hotel |
|---|---|---|
| Bookings | 79,162 | 40,046 |
| Cancellation rate | **41.8%** | 27.8% |
| ADR (EUR) | 107.0 | 96.8 |
| Avg. length of stay (nights) | 2.9 | 4.1 |
| Room revenue attached to cancelled bookings (EUR) | 10.9M | 5.8M |

## Business insights
![Monthly KPIs](reports/figures/01_monthly_kpis.png)

1. **Cancellations are the largest revenue lever.** At the City Hotel, room revenue attached to cancelled bookings equals ~75% of realised revenue.
2. **Lead time is the clearest early-warning signal**: ≈10% of last-week bookings cancel vs. ≈65% of bookings made more than a year ahead.
3. **Seasonality differs by property.** Resort ADR roughly triples from winter to August; City Hotel pricing is flatter. One pricing/overbooking policy for both would leave money on the table.
4. **Online travel agents bring the largest share of revenue but cancel more often** than direct and corporate bookings. This argues for channel-specific terms and direct-booking incentives.
5. **Events feed the hotels** *(synthetic)*: international conferences and trade fairs generate tens of thousands of room nights per year, so the event calendar becomes a regressor for demand forecasting.
6. **E-learning dropout** *(synthetic)* is highest for long, advanced and self-paid courses; employer-sponsored learners complete more often.

<p float="left">
  <img src="reports/figures/03_cancellation_drivers.png" width="100%"/>
  <img src="reports/figures/04_channels.png" width="49%"/>
  <img src="reports/figures/02_seasonality.png" width="49%"/>
  <img src="reports/figures/05_events_overview.png" width="100%"/>
</p>

## Cancellation model
**What makes it production-realistic**
* **No target leakage.** `reservation_status`, `reservation_status_date`, `assigned_room_type`, `booking_changes` and `required_car_parking_spaces` are only known after the outcome and are excluded.
* **Temporal validation.** Train: arrivals Jul 2015 – Jun 2016 · tune: Jul – Dec 2016 · refit on both · **test: Jan – Aug 2017**.
* **Honest numbers.** A naive random split on the same data gives ROC-AUC **0.946**; on truly future bookings it is **0.882**. Many public notebooks report the former.
* **Decision, not just a score.** The threshold is chosen to maximise the expected value of overbooking:
  resell a flagged room and recover 60% of the booking value if the guest cancels, pay 120% if the guest shows up and must be relocated.
  Best threshold 0.48 → flags 29% of bookings → **≈ €1.27M net value** on the 2017 test period.

![Model evaluation](reports/figures/07_cancellation_model_eval.png)

**Explainability (SHAP).** Deposit type (non-refundable group blocks), source country and booking agent describe *who* books;
special requests lower the risk (guests who personalise a stay intend to come); long lead times and prior cancellations raise it.

<img src="reports/figures/09_shap_summary.png" width="70%"/>

**Recommended actions**
1. Risk-based overbooking per arrival date, using summed cancellation probabilities.
2. Require deposits for high-risk, long-lead bookings from high-risk agents.
3. Send reminder / upsell e-mails to medium-risk guests: a special request is associated with lower risk.

## Project structure
```
├── data/
│   ├── raw/                 # downloaded public data (not committed)
│   └── synthetic/           # simulated events & e-learning data (committed, reproducible, seed 42)
├── notebooks/
│   ├── 01_eda_business_insights.ipynb
│   └── 02_cancellation_model.ipynb
├── reports/
│   ├── figures/             # all charts used in this README
│   └── metrics/             # model metrics (JSON) and KPI tables
├── src/hei/
│   ├── config.py
│   ├── kpis.py              # Occupancy, ADR, RevPAR, cancellation KPIs
│   ├── data/                # download, cleaning, synthetic generators
│   ├── models/              # cancellation model (+ future models)
│   └── viz/                 # chart style and figure generation
├── tests/                   # pytest unit tests (run in GitHub Actions)
├── Makefile
└── requirements.txt
```

## How to run
```bash
git clone https://github.com/alishadabi98/hospitality-events-intelligence.git
cd hospitality-events-intelligence
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
make setup        # install dependencies + the hei package
make all          # download data -> synthetic data -> EDA figures -> train model
make test         # unit tests
```
Without `make`: `pip install -r requirements.txt && pip install -e .`, then `python -m hei.data.download`, `python -m hei.data.synthetic`, `python -m hei.viz.eda_figures`, `python -m hei.models.cancellation`.

## Roadmap
- [x] **Phase 1:** data pipeline, synthetic generators, EDA & KPIs, cancellation model with SHAP
- [ ] **Phase 2:** demand & ADR forecasting with the event calendar as an external regressor
- [ ] **Phase 3:** guest segmentation (RFM-style + K-Means) and e-learning dropout early-warning model
- [ ] **Phase 4:** Streamlit dashboard, FastAPI scoring endpoint, MLflow experiment tracking

## About the company
**BAHAR HOSPITALITY CENTER LLC** («ԲԱՀԱՐ ՀՈՍՓԻԹԱԼԻԹԻ ՍԵՆԹԵՐ» ՍՊԸ) — established 19 March 2019, Arabkir, Yerevan, Armenia.
Activities: hospitality services; event management, exhibitions, trade fairs and promotional activities; e-learning and online training for personnel in the hospitality and event industries.
The company name is used with permission. Model results are based on public and simulated data and do not represent the company's actual figures.

## Author
**Ali Shadabi** — M.Sc. Applied Computer Science · [GitHub](https://github.com/alishadabi98)

Data citation: Antonio, N., de Almeida, A., & Nunes, L. (2019). *Hotel booking demand datasets.* Data in Brief, 22, 41–49. https://doi.org/10.1016/j.dib.2018.11.126
