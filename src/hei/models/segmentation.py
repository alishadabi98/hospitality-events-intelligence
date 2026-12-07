"""Booking segmentation with K-Means.

The public data has no guest id, so classic RFM per customer is not possible.
Instead I cluster bookings by stay behaviour and then describe each cluster.
"""
import json

import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from hei.config import FIGURES, METRICS, SEED
from hei.data.bookings import load_bookings
from hei.viz import style
from hei.viz.style import SERIES, TEXT_2

K = 6


def segment_features(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "log_lead_time": np.log1p(df["lead_time"]),
        "log_nights": np.log1p(df["total_nights"]),
        "weekend_share": df["weekend_share"],
        "adr": df["adr"],
        "adults": df["adults"].clip(upper=4),
        "kids": (df["children"] + df["babies"]).clip(upper=3),
        "special_requests": df["total_of_special_requests"],
        "is_repeated_guest": df["is_repeated_guest"],
    })


def choose_k(Z, ks=range(3, 9), sample=15000):
    idx = np.random.default_rng(SEED).choice(len(Z), min(sample, len(Z)), replace=False)
    rows = []
    for k in ks:
        km = KMeans(k, n_init=10, random_state=SEED).fit(Z)
        rows.append((k, km.inertia_, silhouette_score(Z[idx], km.labels_[idx])))
    return pd.DataFrame(rows, columns=["k", "inertia", "silhouette"])


def profile(df: pd.DataFrame, labels) -> pd.DataFrame:
    d = df.assign(segment=labels)
    p = d.groupby("segment").agg(
        bookings=("adr", "size"), median_lead_time=("lead_time", "median"),
        avg_nights=("total_nights", "mean"), weekend_share=("weekend_share", "mean"),
        avg_adr=("adr", "mean"), family_share=("is_family", "mean"),
        avg_special_requests=("total_of_special_requests", "mean"),
        repeat_share=("is_repeated_guest", "mean"), city_hotel_share=("hotel", lambda x: (x == "City Hotel").mean()),
        ta_to_share=("distribution_channel", lambda x: (x == "TA/TO").mean()),
        cancellation_rate=("is_canceled", "mean"))
    p["revenue_share"] = d.groupby("segment")["revenue"].sum() / d["revenue"].sum()
    p["share_of_bookings"] = p["bookings"] / p["bookings"].sum()
    return p


def name_segments(p: pd.DataFrame) -> dict:
    """Give clusters readable names from their profile (cluster ids change between runs)."""
    names, left = {}, set(p.index)

    def take(seg, name):
        names[seg] = name
        left.discard(seg)

    take(p["repeat_share"].idxmax(), "Repeat guests")
    take(p.loc[list(left), "weekend_share"].idxmax(), "Weekend breaks")
    take(p.loc[list(left), "median_lead_time"].idxmin(), "Last-minute short stays")
    take(p.loc[list(left), "family_share"].idxmax(), "Families")
    take(p.loc[list(left), "median_lead_time"].idxmax(), "Early planners")
    for s in list(left):
        take(s, "Engaged leisure guests")
    return names


def plot_segments(p: pd.DataFrame):
    p = p.sort_values("share_of_bookings")
    fig, axes = plt.subplots(1, 3, figsize=(16, 4), sharey=True)
    for ax, col, title in [(axes[0], "share_of_bookings", "Share of bookings"),
                           (axes[1], "revenue_share", "Share of realised room revenue"),
                           (axes[2], "cancellation_rate", "Cancellation rate")]:
        ax.barh(p.index, p[col], color=SERIES[0], height=0.55)
        ax.xaxis.set_major_formatter(mtick.PercentFormatter(1))
        ax.set_title(title)
        for b in ax.patches:
            ax.annotate(f"{b.get_width():.0%}", (b.get_width(), b.get_y() + b.get_height() / 2),
                        xytext=(4, 0), textcoords="offset points", va="center", fontsize=9, color=TEXT_2)
    fig.tight_layout()
    style.save(fig, FIGURES / "12_booking_segments.png")


def main():
    style.apply()
    df = load_bookings()
    Z = StandardScaler().fit_transform(segment_features(df))
    scores = choose_k(Z)
    scores.round(4).to_csv(METRICS / "segmentation_k_scores.csv", index=False)
    km = KMeans(K, n_init=10, random_state=SEED).fit(Z)
    p = profile(df, km.labels_)
    p.index = p.index.map(name_segments(p))
    plot_segments(p)
    p.round(3).to_csv(METRICS / "booking_segments.csv")
    (METRICS / "segmentation.json").write_text(json.dumps(
        {"k": K, "silhouette": float(scores.set_index("k").loc[K, "silhouette"])}, indent=2))
    print(scores.round(3))
    print(p.round(2).T)


if __name__ == "__main__":
    main()
