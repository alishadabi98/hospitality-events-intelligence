"""Streamlit dashboard.

Run:  streamlit run app/dashboard.py
"""
import json
from datetime import date, timedelta

import joblib
import pandas as pd
import streamlit as st

from hei.config import FIGURES, HOTEL_BOOKINGS_FILE, METRICS, SYNTHETIC
from hei.data.bookings import load_bookings
from hei.data.download import download
from hei.kpis import headline_kpis, monthly_kpis
from hei.models import cancellation
from hei.serving import Booking, to_frame

st.set_page_config(page_title="Hospitality & Events Intelligence", layout="wide")


@st.cache_data
def bookings():
    if not HOTEL_BOOKINGS_FILE.exists():
        download()
    return load_bookings()


@st.cache_data
def kpis(df):
    m = monthly_kpis(df)
    m["month"] = m["month"].dt.to_timestamp()
    return m, headline_kpis(df)


@st.cache_resource
def model():
    if not cancellation.MODEL_FILE.exists():
        with st.spinner("Training the cancellation model (first run only)..."):
            cancellation.main()
    return joblib.load(cancellation.MODEL_FILE)


df = bookings()
monthly, headline = kpis(df)

st.title("Hospitality & Events Intelligence")
st.caption("BAHAR HOSPITALITY CENTER LLC · hotel data: public Hotel Booking Demand dataset (2015-2017) · "
           "events and e-learning: simulated data")

tab_kpi, tab_risk, tab_seg, tab_fc, tab_other = st.tabs(
    ["Hotel KPIs", "Cancellation risk", "Booking segments", "Demand forecast", "Events & e-learning"])

with tab_kpi:
    hotel = st.radio("Hotel", ["City Hotel", "Resort Hotel"], horizontal=True)
    h = headline.loc[hotel]
    c = st.columns(4)
    c[0].metric("Bookings", f"{h.bookings:,.0f}")
    c[1].metric("Cancellation rate", f"{h.cancellation_rate:.1%}")
    c[2].metric("ADR", f"{h.adr:,.1f} EUR")
    c[3].metric("Average stay", f"{h.avg_length_of_stay:.1f} nights")
    m = monthly[(monthly.hotel == hotel) & (monthly.month >= "2015-09-01")].set_index("month")
    left, right = st.columns(2)
    left.subheader("Occupancy (estimated)")
    left.line_chart(m["occupancy"])
    right.subheader("ADR and RevPAR (EUR)")
    right.line_chart(m[["adr", "revpar"]])
    st.subheader("Cancellation rate by arrival month")
    st.bar_chart(m["cancellation_rate"])
    st.caption("Capacity is estimated as the 99th percentile of rooms sold per day, so occupancy and RevPAR are estimates.")

with tab_risk:
    bundle = model()
    res = json.loads((METRICS / "cancellation_model.json").read_text())
    st.write(f"LightGBM, tested on 2017 arrivals: ROC-AUC {res['lightgbm@0.5']['roc_auc']:.3f}. "
             f"Bookings above {bundle['threshold']:.2f} are flagged for overbooking.")
    with st.form("booking"):
        a, b, c = st.columns(3)
        hotel_in = a.selectbox("Hotel", ["City Hotel", "Resort Hotel"])
        booked = a.date_input("Booking date", date(2017, 3, 1))
        arrival = a.date_input("Arrival date", date(2017, 6, 15))
        wk = b.number_input("Weekend nights", 0, 20, 1)
        wd = b.number_input("Week nights", 0, 40, 2)
        adults = b.number_input("Adults", 1, 6, 2)
        children = b.number_input("Children", 0, 5, 0)
        adr = b.number_input("ADR (EUR)", 0.0, 500.0, 100.0)
        segment = c.selectbox("Market segment", ["Online TA", "Offline TA/TO", "Direct", "Corporate", "Groups"])
        channel = c.selectbox("Channel", ["TA/TO", "Direct", "Corporate", "GDS"])
        deposit = c.selectbox("Deposit", ["No Deposit", "Non Refund", "Refundable"])
        requests = c.number_input("Special requests", 0, 5, 0)
        prev_c = c.number_input("Previous cancellations", 0, 20, 0)
        repeat = c.checkbox("Repeat guest")
        go = st.form_submit_button("Estimate risk")
    if go:
        if arrival < booked:
            st.error("Arrival date must be after the booking date.")
        else:
            booking = Booking(hotel=hotel_in, booking_date=booked, arrival_date=arrival,
                              stays_in_weekend_nights=wk, stays_in_week_nights=wd, adults=adults,
                              children=children, adr=adr, market_segment=segment,
                              distribution_channel=channel, deposit_type=deposit,
                              total_of_special_requests=requests, previous_cancellations=prev_c,
                              is_repeated_guest=repeat, agent="9" if channel == "TA/TO" else "none")
            p = float(cancellation.score(bundle, to_frame([booking]))[0])
            st.metric("Cancellation probability", f"{p:.0%}")
            if p >= bundle["threshold"]:
                st.warning("High risk: this room can be counted for overbooking.")
            else:
                st.success("Below the overbooking threshold.")
    st.image(str(FIGURES / "09_shap_summary.png"), width=650)

with tab_seg:
    seg = pd.read_csv(METRICS / "booking_segments.csv", index_col=0)
    st.subheader("Booking segments (K-Means, k = 6)")
    show = seg[["share_of_bookings", "revenue_share", "median_lead_time", "avg_adr", "cancellation_rate"]]
    st.dataframe(show.style.format({"share_of_bookings": "{:.0%}", "revenue_share": "{:.0%}",
                                    "median_lead_time": "{:.0f}", "avg_adr": "{:.0f}",
                                    "cancellation_rate": "{:.0%}"}))
    st.bar_chart(seg[["share_of_bookings", "revenue_share"]])

with tab_fc:
    fc = json.loads((METRICS / "demand_forecast.json").read_text())
    rows = [{"horizon": k[1:] + " days", "model": m, "WAPE": v["wape"]}
            for k, r in fc.items() for m, v in r["rooms"].items()]
    st.subheader("Rooms sold per night: forecast error on 2017")
    st.dataframe(pd.DataFrame(rows).pivot(index="horizon", columns="model", values="WAPE")
                 .style.format("{:.1%}"))
    st.image(str(FIGURES / "10_demand_forecast.png"))

with tab_other:
    st.info("This tab uses simulated data.")
    ev = pd.read_csv(SYNTHETIC / "events.csv")
    y = ev.groupby("year").agg(events=("event_id", "size"), revenue_usd=("revenue_usd", "sum"),
                               profit_usd=("profit_usd", "sum"))
    left, right = st.columns(2)
    left.subheader("Events per year")
    left.bar_chart(y["events"])
    right.subheader("Revenue and profit per year (USD)")
    right.bar_chart(y[["revenue_usd", "profit_usd"]], stack=False)
    enr = pd.read_csv(SYNTHETIC / "elearning_enrollments.csv").merge(
        pd.read_csv(SYNTHETIC / "elearning_courses.csv"), on="course_id")
    st.subheader("E-learning dropout rate by course")
    st.bar_chart(enr.groupby("title")["dropped_out"].mean().sort_values(), horizontal=True)
