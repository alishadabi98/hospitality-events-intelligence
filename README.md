# Hospitality & Events Intelligence

Data analysis and machine learning project for BAHAR HOSPITALITY CENTER LLC (Yerevan, Armenia). The company works in three areas: hospitality services, events/exhibitions/trade fairs, and e-learning for hospitality and event staff. This repo covers all three, starting with hotel bookings.

It contains KPI analysis, a booking cancellation model, a daily demand forecast, booking segmentation, an e-learning dropout model, a Streamlit dashboard and a small REST API.

## Data

| Dataset | Size | Source |
|---|---|---|
| Hotel bookings, city hotel + resort hotel, Jul 2015 to Aug 2017 | 119,390 rows | Public dataset from Antonio, Almeida & Nunes (2019), *Data in Brief* 22 |
| Events and exhibitions, 2019 to 2025 | 665 events | Simulated, see `src/hei/data/synthetic.py` |
| E-learning courses / learners / enrollments | 12 / 4,200 / 8,156 | Simulated, see `src/hei/data/synthetic.py` |

The company's own operational data is confidential, so the events and e-learning tables are simulated. The generator uses explicit assumptions: Yerevan's spring and autumn event seasons, Armenian public holidays, the COVID-19 drop in 2020-21, and growth after 2022. All of them are parameters at the top of the file. Charts built on this data are marked "(synthetic)".

The hotel data has no room inventory. I estimate each hotel's capacity as the 99th percentile of rooms sold per day, so occupancy and RevPAR in this repo are estimates.

## Results so far

### KPIs (2015-2017)

| | City Hotel | Resort Hotel |
|---|---|---|
| Bookings | 79,162 | 40,046 |
| Cancellation rate | 41.8% | 27.8% |
| ADR (EUR) | 107.0 | 96.8 |
| Average stay (nights) | 2.9 | 4.1 |
| Room revenue of cancelled bookings (EUR) | 10.9M | 5.8M |

![Monthly KPIs](reports/figures/01_monthly_kpis.png)

Main findings:

- **Cancellations are the biggest problem.** At the City Hotel the room revenue of cancelled bookings is about 75% of the revenue that was actually realised.
- **Lead time matters a lot.** 10% of bookings made within a week of arrival are cancelled, compared with 68% of bookings made more than a year ahead.
- **The two hotels have different seasons.** Resort ADR goes from about 50 EUR in January to 174 EUR in August. City Hotel ADR stays between 85 and 122 EUR, and its cancellation rate is high all year (37-46%).
- **Travel agents and tour operators (TA/TO)** bring 80% of room revenue, but 41% of their bookings are cancelled, against 18% for direct bookings.
- **Non-refundable deposits show a 99% cancellation rate.** This is not causal: 97% of these bookings come from Portugal, mostly group and offline-agency blocks with an average lead time of 213 days. I treat it as a quirk of this dataset, not as a rule.
- *(synthetic)* Event volume peaks in May-June and September-October, and international events generate hotel room nights. With real data from one city, the event calendar would be a natural input for hotel demand forecasting. Here the hotel data is from Portugal and the events are simulated for Yerevan, so I don't join them.
- *(synthetic)* E-learning dropout is higher for long courses (38% for 20+ hour courses vs. 24% for courses up to 10 hours) and for self-paid learners.

![Cancellation drivers](reports/figures/03_cancellation_drivers.png)

### Cancellation model

Goal: estimate at booking time how likely a reservation is to be cancelled.

Setup:
- Columns that are only known after the outcome are removed: `reservation_status`, `reservation_status_date`, `assigned_room_type`, `booking_changes`, `required_car_parking_spaces` (it is 0 for every cancelled booking).
- `country` is removed too. The dataset paper says hotels often only learn the guest's real nationality at check-in, so for cancelled bookings the value is less reliable and partly reflects the outcome. With `country` the test ROC-AUC would be 0.881 instead of 0.837, but I don't trust that extra gain.
- Split by time instead of randomly: train on arrivals Jul 2015 - Jun 2016, choose hyperparameters on Jul - Dec 2016, refit on both, test on Jan - Aug 2017.
- Baseline: logistic regression. Main model: LightGBM, with the number of leaves and trees chosen on the validation period (9 combinations).

Test results on 2017 arrivals (40,619 bookings):

| | Logistic regression | LightGBM |
|---|---|---|
| ROC-AUC | 0.821 | 0.837 |
| PR-AUC | 0.793 | 0.799 |
| Brier score | 0.160 | 0.159 |

With a random 75/25 split the same model gets ROC-AUC 0.878. That number is too optimistic because the model sees bookings from the same weeks and groups it is tested on. The time-based number is closer to what a hotel would get in practice.

**Choosing the threshold.** I picked the cut-off from a simple overbooking calculation instead of using 0.5. If a flagged booking really cancels, the room is resold and the hotel recovers 60% of its value. If the guest arrives anyway, relocating them costs 120% of the booking value. These two numbers are my assumptions and can be changed in `cancellation.py`. Under them the best threshold is 0.67, which flags 23% of bookings (84% of them really cancel) and gives about 1.11M EUR net value over the 2017 test period.

![Model evaluation](reports/figures/07_cancellation_model_eval.png)

SHAP shows that deposit type, number of special requests and booking agent have the largest effect. More special requests lower the risk, while longer lead time and earlier cancellations raise it.

<img src="reports/figures/09_shap_summary.png" width="650"/>

### Demand forecast

Goal: forecast rooms sold per night for each hotel 7, 14 and 30 days in advance.

The main input is "on the books" (OTB): bookings that already exist on the forecast date and are not cancelled yet. I rebuilt this from the booking and cancellation dates, so for every night and horizon the model only sees what was known at that time. The model predicts the remaining pickup (final rooms minus OTB) from OTB, booking pace over the previous week, recent actuals and calendar features including Portuguese public holidays.

WAPE on nights in Jan - Aug 2017 (train: Oct 2015 - Dec 2016):

| Forecast made | Seasonal naive | Pickup model | LightGBM |
|---|---|---|---|
| 7 days before | 10.8% | 4.5% | 3.5% |
| 14 days before | 11.0% | 6.7% | 4.3% |
| 30 days before | 14.0% | 11.0% | 5.6% |

Seasonal naive = same weekday in the latest known week. Pickup model = OTB + average pickup by hotel and weekday (a common method in hotels).

![Demand forecast](reports/figures/10_demand_forecast.png)

I also tried forecasting ADR the same way, but LightGBM was not better than the simple baseline (average ADR of the bookings on the books, MAE 1.2-2.8 EUR). At these horizons most rooms are already sold, so the ADR of the night is almost fixed. Details are in `notebooks/03_demand_forecast.ipynb`.

### Booking segments

The data has no guest id, so customer-level RFM is not possible. I clustered bookings by stay behaviour (lead time, nights, weekend share, ADR, party size, special requests, repeat guest) with K-Means, k = 6. Silhouette scores are low for every k (about 0.2), so I chose k by how clearly the groups can be described.

| Segment | Bookings | Revenue share | Median lead time | ADR (EUR) | Cancellation |
|---|---|---|---|---|---|
| Early planners | 38% | 33% | 143 days | 87 | 51% |
| Engaged leisure guests | 20% | 36% | 73 days | 136 | 28% |
| Last-minute short stays | 19% | 9% | 9 days | 86 | 25% |
| Weekend breaks | 13% | 8% | 34 days | 93 | 32% |
| Families | 7% | 12% | 67 days | 161 | 37% |
| Repeat guests | 3% | 2% | 3 days | 65 | 15% |

Early planners are where most cancellations come from, so deposit and overbooking rules matter most there. Engaged leisure guests and families bring almost half of the revenue with 27% of the bookings and are the natural target for upselling and packages.

### E-learning dropout model (simulated data)

After a learner's first week in a course, the model estimates the risk that they will not finish. Features are the learner profile, the course, payment type and first-week activity. Train: enrollments before 2025, test: 2025 (1,995 enrollments).

| | Logistic regression | LightGBM |
|---|---|---|
| ROC-AUC | 0.69 | 0.67 |
| Dropouts reached by contacting the top 30% | 49% | 47% |

Since the data comes from my own generator, the model can only rediscover the rules written there. Logistic regression wins because the generator uses a linear formula on the logit scale. SHAP picks up the same drivers I put in (first quiz score, forum activity, payment type, days until first login), which is mainly a check that the pipeline works.

## Dashboard and API

`app/dashboard.py` is a Streamlit dashboard with five tabs: hotel KPIs, a cancellation risk form, booking segments, demand forecast results and the (simulated) events and e-learning data.

`app/api.py` serves the cancellation model with FastAPI. It takes bookings in the form a booking system would send them (dates, nights, guests, channel, ...) and computes the model features itself, using the same code path as training.

```bash
uvicorn app.api:app --reload
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" \
     -d '[{"arrival_date": "2017-08-10", "booking_date": "2017-02-01", "deposit_type": "No Deposit"}]'
# [{"cancel_probability": 0.7149, "overbook": true}]
```

Interactive docs are at http://127.0.0.1:8000/docs.

## Repository layout

```
data/synthetic/     simulated events and e-learning data (seed 42)
data/raw/           downloaded hotel data, not committed
notebooks/          01 EDA, 02 cancellation, 03 demand forecast, 04 segments, 05 dropout
reports/figures/    charts
reports/metrics/    model metrics and KPI tables
src/hei/            package code: data loading, KPIs, models, plotting
app/                Streamlit dashboard and FastAPI service
tests/              pytest tests, run by GitHub Actions
kaggle/             dataset and notebook prepared for Kaggle (see kaggle/README.md)
```

## Running it

```bash
git clone https://github.com/alishadabi98/hospitality-events-intelligence.git
cd hospitality-events-intelligence
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .

python -m hei.data.download      # hotel bookings csv
python -m hei.data.synthetic     # events + e-learning tables
python -m hei.viz.eda_figures    # charts and KPI table
python -m hei.models.cancellation
python -m hei.models.demand
python -m hei.models.segmentation
python -m hei.models.dropout
pytest -q

streamlit run app/dashboard.py   # dashboard
uvicorn app.api:app --reload     # API
```

With `make` installed, `make setup` and `make all` do the same.

## Possible next steps

- Track experiments with MLflow
- Retrain the cancellation model on a rolling window and monitor drift
- Replace the simulated events and e-learning data with real (anonymised) records

## About the company

BAHAR HOSPITALITY CENTER LLC («ԲԱՀԱՐ ՀՈՍՓԻԹԱԼԻԹԻ ՍԵՆԹԵՐ» ՍՊԸ) was founded on 19 March 2019 in Yerevan. Its activities are hospitality services; event management, exhibitions, trade fairs and promotion; and e-learning for staff in the hospitality and event industries. The name is used with the company's permission. The results here come from public and simulated data and are not the company's real figures.

## Author

Ali Shadabi, M.Sc. Applied Computer Science

Data citation: Antonio, N., de Almeida, A., & Nunes, L. (2019). Hotel booking demand datasets. *Data in Brief*, 22, 41-49. https://doi.org/10.1016/j.dib.2018.11.126
