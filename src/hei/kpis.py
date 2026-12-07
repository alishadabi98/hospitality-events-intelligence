"""Hospitality KPIs: occupancy, ADR, RevPAR, cancellation rate.

The public dataset has no room inventory, so capacity is *estimated* per hotel as
the 99th percentile of daily occupied rooms. Occupancy and RevPAR are therefore
proxies, clearly labelled as such in reports.
"""
import numpy as np
import pandas as pd


def daily_occupancy(df: pd.DataFrame) -> pd.DataFrame:
    """Expand non-cancelled stays into one row per occupied room-night."""
    stays = df.loc[(df["is_canceled"] == 0) & (df["total_nights"] > 0),
                   ["hotel", "arrival_date", "total_nights", "adr"]]
    idx = np.repeat(stays.index.values, stays["total_nights"].values)
    nights = stays.loc[idx].copy()
    nights["offset"] = nights.groupby(level=0).cumcount()
    nights["date"] = nights["arrival_date"] + pd.to_timedelta(nights["offset"], unit="D")
    daily = (nights.groupby(["hotel", "date"])
             .agg(rooms_sold=("adr", "size"), room_revenue=("adr", "sum"))
             .reset_index())
    return daily


def estimate_capacity(daily: pd.DataFrame, q: float = 0.99) -> pd.Series:
    return daily.groupby("hotel")["rooms_sold"].quantile(q).round()


def monthly_kpis(df: pd.DataFrame) -> pd.DataFrame:
    """Monthly KPI table per hotel (by arrival / stay month)."""
    daily = daily_occupancy(df)
    cap = estimate_capacity(daily)
    daily["capacity"] = daily["hotel"].map(cap)
    daily["month"] = daily["date"].dt.to_period("M")
    m = (daily.groupby(["hotel", "month"])
         .agg(rooms_sold=("rooms_sold", "sum"), room_revenue=("room_revenue", "sum"),
              days=("date", "nunique"), capacity=("capacity", "first"))
         .reset_index())
    m["available_rooms"] = m["capacity"] * m["days"]
    m["occupancy"] = m["rooms_sold"] / m["available_rooms"]
    m["adr"] = m["room_revenue"] / m["rooms_sold"]
    m["revpar"] = m["room_revenue"] / m["available_rooms"]

    b = df.assign(month=df["arrival_date"].dt.to_period("M"))
    c = (b.groupby(["hotel", "month"])
         .agg(bookings=("is_canceled", "size"), cancellation_rate=("is_canceled", "mean"),
              avg_lead_time=("lead_time", "mean"))
         .reset_index())
    out = m.merge(c, on=["hotel", "month"], how="left")
    # trim partial edge months created by stays spilling past the data window
    out = out[(out["month"] >= pd.Period("2015-07", "M")) & (out["month"] <= pd.Period("2017-08", "M"))]
    return out


def headline_kpis(df: pd.DataFrame) -> pd.DataFrame:
    kept = df[df["is_canceled"] == 0]
    g = df.groupby("hotel")
    out = pd.DataFrame({
        "bookings": g.size(),
        "cancellation_rate": g["is_canceled"].mean(),
        "adr": kept.groupby("hotel").apply(lambda x: (x.adr * x.total_nights).sum() / x.total_nights.sum()),
        "avg_length_of_stay": kept.groupby("hotel")["total_nights"].mean(),
        "avg_lead_time_days": g["lead_time"].mean(),
        "repeat_guest_share": g["is_repeated_guest"].mean(),
        "realised_revenue": kept.groupby("hotel")["revenue"].sum(),
        "lost_revenue_cancellations": df[df.is_canceled == 1].assign(
            v=lambda x: x.adr * x.total_nights).groupby("hotel")["v"].sum(),
    })
    return out
