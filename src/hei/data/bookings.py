"""Load and clean the hotel bookings data."""
import numpy as np
import pandas as pd

from hei.config import HOTEL_BOOKINGS_FILE

MONTHS = ["January", "February", "March", "April", "May", "June", "July",
          "August", "September", "October", "November", "December"]

# Columns that are only known AFTER the outcome (cancellation) happens.
# Using them for prediction would be target leakage.
LEAKY_COLUMNS = [
    "reservation_status",       # literally the outcome
    "reservation_status_date",  # date of cancellation / check-out
    "assigned_room_type",       # assigned at check-in
    "booking_changes",          # accumulates until arrival / cancellation
    "required_car_parking_spaces",  # recorded at arrival (0 for all cancellations)
    "country",                  # often only known at check-in (Antonio et al., 2019)
]


def load_raw(path=HOTEL_BOOKINGS_FILE) -> pd.DataFrame:
    return pd.read_csv(path, na_values=["NULL", "NA"], keep_default_na=True)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Typing, derived columns and removal of impossible records."""
    df = df.copy()
    df["children"] = df["children"].fillna(0).astype(int)
    df["country"] = df["country"].fillna("Unknown")
    df["agent"] = df["agent"].fillna(0).astype(int).astype(str).replace("0", "none")
    df["has_company"] = df["company"].notna().astype(int)
    df = df.drop(columns=["company"])

    month_num = df["arrival_date_month"].map({m: i + 1 for i, m in enumerate(MONTHS)})
    df["arrival_date"] = pd.to_datetime(dict(
        year=df["arrival_date_year"], month=month_num, day=df["arrival_date_day_of_month"]))
    df["arrival_month"] = month_num
    df["arrival_dow"] = df["arrival_date"].dt.dayofweek
    df["booking_date"] = df["arrival_date"] - pd.to_timedelta(df["lead_time"], unit="D")

    df["total_nights"] = df["stays_in_weekend_nights"] + df["stays_in_week_nights"]
    df["total_guests"] = df["adults"] + df["children"] + df["babies"]
    df["weekend_share"] = np.where(
        df["total_nights"] > 0, df["stays_in_weekend_nights"] / df["total_nights"].clip(lower=1), 0)
    df["is_family"] = ((df["children"] + df["babies"]) > 0).astype(int)
    df["revenue"] = np.where(df["is_canceled"] == 0, df["adr"] * df["total_nights"], 0.0)

    # Remove impossible / corrupt records
    bad = (
        (df["total_guests"] == 0)
        | (df["adr"] < 0)
        | (df["adr"] > 1000)  # single 5400 EUR outlier
        | (df["total_nights"] == 0) & (df["adr"] > 0)
    )
    return df.loc[~bad].reset_index(drop=True)


def load_bookings() -> pd.DataFrame:
    return clean(load_raw())
