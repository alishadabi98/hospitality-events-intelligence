"""On-the-books (OTB) data for forecasting.

For a stay night d and a forecast date t = d - h, the rooms "on the books" are the
bookings that were already made by t and not yet cancelled by t. This is the main
input revenue managers use for short-term forecasting.
"""
import numpy as np
import pandas as pd

HORIZONS = [7, 14, 30]
PACE_LAG = 7  # OTB is also computed at h + 7 to measure booking pace


def booking_nights(df: pd.DataFrame) -> pd.DataFrame:
    """One row per booked room-night, cancelled bookings included."""
    b = df.loc[df["total_nights"] > 0].copy()
    b["cancel_date"] = pd.to_datetime(b["reservation_status_date"])
    # a booking that was not cancelled stays on the books for good
    b.loc[b["is_canceled"] == 0, "cancel_date"] = pd.Timestamp("2100-01-01")
    idx = np.repeat(b.index.values, b["total_nights"].values)
    n = b.loc[idx, ["hotel", "arrival_date", "booking_date", "cancel_date", "is_canceled", "adr"]]
    n = n.assign(night=n["arrival_date"] + pd.to_timedelta(n.groupby(level=0).cumcount(), unit="D"))
    return n.reset_index(drop=True)


def build_daily(df: pd.DataFrame, horizons=HORIZONS, start="2015-10-01", end="2017-08-31") -> pd.DataFrame:
    """Daily table per hotel: actual rooms and ADR, plus OTB rooms and OTB ADR for each horizon."""
    n = booking_nights(df)
    n = n[(n["night"] >= start) & (n["night"] <= end)]
    stayed = n[n["is_canceled"] == 0]
    out = (stayed.groupby(["hotel", "night"])
           .agg(rooms=("adr", "size"), adr=("adr", "mean")).reset_index())
    for h in horizons:
        t = n["night"] - pd.Timedelta(days=h)
        on_books = n[(n["booking_date"] <= t) & (n["cancel_date"] > t)]
        g = (on_books.groupby(["hotel", "night"])
             .agg(**{f"otb_{h}": ("adr", "size"), f"otb_adr_{h}": ("adr", "mean")}).reset_index())
        out = out.merge(g, on=["hotel", "night"], how="left")
        out[f"otb_{h}"] = out[f"otb_{h}"].fillna(0)
    return out.sort_values(["hotel", "night"]).reset_index(drop=True)
