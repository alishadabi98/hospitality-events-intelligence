"""Generate the EDA / business-insight figures used in the README."""
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd

from hei.config import FIGURES, METRICS, SYNTHETIC
from hei.data.bookings import load_bookings
from hei.kpis import headline_kpis, monthly_kpis
from hei.viz import style
from hei.viz.style import HOTEL_COLORS, SERIES, TEXT_2

MONTH_ABBR = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def fig_monthly_kpis(m: pd.DataFrame):
    # Jul-Aug 2015 are excluded: the City Hotel series ramps up in the source data
    m = m[m["month"] >= pd.Period("2015-09", "M")]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for metric, ax, title, fmt in [
        ("occupancy", axes[0], "Occupancy (estimated)", mtick.PercentFormatter(1)),
        ("adr", axes[1], "ADR (EUR)", mtick.StrMethodFormatter("{x:,.0f}")),
        ("revpar", axes[2], "RevPAR (EUR, estimated)", mtick.StrMethodFormatter("{x:,.0f}")),
    ]:
        for hotel, g in m.groupby("hotel"):
            ax.plot(g["month"].dt.to_timestamp(), g[metric], color=HOTEL_COLORS[hotel], label=hotel)
        ax.set_title(title)
        ax.yaxis.set_major_formatter(fmt)
        ax.tick_params(axis="x", rotation=30)
    axes[0].legend(loc="lower left")
    fig.suptitle("Monthly KPIs by hotel, Sep 2015 to Aug 2017", x=0.01, ha="left", fontsize=14, fontweight="bold")
    fig.tight_layout()
    style.save(fig, FIGURES / "01_monthly_kpis.png")


def fig_seasonality(df):
    kept = df[df.is_canceled == 0]
    adr = kept.groupby(["hotel", "arrival_month"]).apply(
        lambda x: (x.adr * x.total_nights).sum() / max(x.total_nights.sum(), 1)).unstack(0)
    canc = df.groupby(["arrival_month", "hotel"]).is_canceled.mean().unstack()
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    for h in adr.columns:
        axes[0].plot(adr.index, adr[h], marker="o", ms=5, color=HOTEL_COLORS[h], label=h)
        axes[1].plot(canc.index, canc[h], marker="o", ms=5, color=HOTEL_COLORS[h], label=h)
    axes[0].set_title("Average daily rate by arrival month (EUR)")
    axes[1].set_title("Cancellation rate by arrival month")
    axes[1].yaxis.set_major_formatter(mtick.PercentFormatter(1))
    for ax in axes:
        ax.set_xticks(range(1, 13), MONTH_ABBR)
    axes[0].legend()
    fig.tight_layout()
    style.save(fig, FIGURES / "02_seasonality.png")


def fig_cancellation_drivers(df):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    # lead time buckets
    bins = [-1, 7, 30, 90, 180, 365, 1000]
    labels = ["0-7", "8-30", "31-90", "91-180", "181-365", "365+"]
    r = df.groupby(pd.cut(df.lead_time, bins, labels=labels), observed=True).is_canceled.mean()
    axes[0].bar(r.index.astype(str), r.values, color=SERIES[0], width=0.6)
    axes[0].set_title("Cancellation rate by lead time (days)")
    # deposit
    r = df.groupby("deposit_type").is_canceled.mean().sort_values()
    axes[1].barh(r.index, r.values, color=SERIES[0], height=0.5)
    axes[1].set_title("Cancellation rate by deposit type")
    # market segment
    seg = df[df.market_segment != "Undefined"]
    r = seg.groupby("market_segment").is_canceled.mean().sort_values()
    axes[2].barh(r.index, r.values, color=SERIES[0], height=0.6)
    axes[2].set_title("Cancellation rate by market segment")
    for ax in axes:
        (ax.yaxis if ax is axes[0] else ax.xaxis).set_major_formatter(mtick.PercentFormatter(1))
    for ax, vals in [(axes[1], None), (axes[2], None)]:
        for p in ax.patches:
            ax.annotate(f"{p.get_width():.0%}", (p.get_width(), p.get_y() + p.get_height() / 2),
                        xytext=(4, 0), textcoords="offset points", va="center", color=TEXT_2, fontsize=9)
    fig.tight_layout()
    style.save(fig, FIGURES / "03_cancellation_drivers.png")


def fig_channels(df):
    kept = df[df.is_canceled == 0]
    g = df.groupby("distribution_channel").agg(bookings=("is_canceled", "size"),
                                               cancel=("is_canceled", "mean"))
    g["revenue_share"] = kept.groupby("distribution_channel").revenue.sum() / kept.revenue.sum()
    g = g[g.bookings > 500].sort_values("revenue_share")
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.barh(g.index, g.revenue_share, color=SERIES[0], height=0.55)
    for y, (rs, c) in enumerate(zip(g.revenue_share, g.cancel)):
        ax.annotate(f"{rs:.0%} of revenue · {c:.0%} cancelled", (rs, y), xytext=(5, 0),
                    textcoords="offset points", va="center", fontsize=9, color=TEXT_2)
    ax.set_xlim(0, 1.05)
    ax.xaxis.set_major_formatter(mtick.PercentFormatter(1))
    ax.set_title("Revenue share and cancellation rate by distribution channel")
    style.save(fig, FIGURES / "04_channels.png")


def fig_events(ev):
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.2))
    ev["event_date"] = pd.to_datetime(ev["event_date"])
    q = ev.set_index("event_date").resample("QE").agg(events=("event_id", "size"))
    axes[0].bar(q.index, q.events, width=60, color=SERIES[0])
    axes[0].axvspan(pd.Timestamp("2020-03-15"), pd.Timestamp("2021-06-30"), color="#d9d9d9", alpha=0.5, lw=0)
    axes[0].text(pd.Timestamp("2020-05-01"), q.events.max() * 0.95, "COVID-19 period", color=TEXT_2, fontsize=9)
    axes[0].set_title("Events per quarter (synthetic)")
    mt = ev.groupby("event_type").agg(margin=("profit_usd", "sum"), rev=("revenue_usd", "sum"))
    mt["margin"] = mt["margin"] / mt["rev"]
    mt = mt.sort_values("margin")
    axes[1].barh(mt.index, mt.margin, color=SERIES[0], height=0.55)
    axes[1].xaxis.set_major_formatter(mtick.PercentFormatter(1))
    for p in axes[1].patches:
        axes[1].annotate(f"{p.get_width():.0%}", (p.get_width(), p.get_y() + p.get_height() / 2),
                         xytext=(4, 0), textcoords="offset points", va="center", color=TEXT_2, fontsize=9)
    axes[1].set_title("Profit margin by event type (synthetic)")
    fig.tight_layout()
    style.save(fig, FIGURES / "05_events_overview.png")


def fig_elearning(enr, courses):
    d = enr.merge(courses, on="course_id")
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.2))
    r = d.groupby("title").dropped_out.mean().sort_values()
    axes[0].barh(r.index, r.values, color=SERIES[0], height=0.6)
    axes[0].xaxis.set_major_formatter(mtick.PercentFormatter(1))
    axes[0].set_title("Dropout rate by course (synthetic)")
    r = d.groupby("payment_type").dropped_out.mean().sort_values()
    axes[1].bar(r.index, r.values, color=SERIES[0], width=0.5)
    axes[1].yaxis.set_major_formatter(mtick.PercentFormatter(1))
    for p in axes[1].patches:
        axes[1].annotate(f"{p.get_height():.0%}", (p.get_x() + p.get_width() / 2, p.get_height()),
                         xytext=(0, 4), textcoords="offset points", ha="center", color=TEXT_2, fontsize=9)
    axes[1].set_title("Dropout rate by payment type (synthetic)")
    fig.tight_layout()
    style.save(fig, FIGURES / "06_elearning_dropout.png")


def main():
    style.apply()
    df = load_bookings()
    m = monthly_kpis(df)
    head = headline_kpis(df)
    head.round(3).to_csv(METRICS / "headline_kpis.csv")
    print(head.round(2).T)
    fig_monthly_kpis(m)
    fig_seasonality(df)
    fig_cancellation_drivers(df)
    fig_channels(df)
    fig_events(pd.read_csv(SYNTHETIC / "events.csv"))
    fig_elearning(pd.read_csv(SYNTHETIC / "elearning_enrollments.csv"),
                  pd.read_csv(SYNTHETIC / "elearning_courses.csv"))
    print(f"Figures written to {FIGURES}")


if __name__ == "__main__":
    main()
