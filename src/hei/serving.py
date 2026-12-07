"""Turn raw booking input (as a hotel system would send it) into model features."""
from datetime import date

import pandas as pd
from pydantic import BaseModel, Field


class Booking(BaseModel):
    hotel: str = Field("City Hotel", description="'City Hotel' or 'Resort Hotel'")
    arrival_date: date
    booking_date: date
    stays_in_weekend_nights: int = Field(1, ge=0)
    stays_in_week_nights: int = Field(2, ge=0)
    adults: int = Field(2, ge=0)
    children: int = Field(0, ge=0)
    babies: int = Field(0, ge=0)
    meal: str = "BB"
    market_segment: str = "Online TA"
    distribution_channel: str = "TA/TO"
    reserved_room_type: str = "A"
    deposit_type: str = "No Deposit"
    customer_type: str = "Transient"
    agent: str = Field("9", description="agent id as text, 'none' if booked without an agent")
    has_company: bool = False
    is_repeated_guest: bool = False
    previous_cancellations: int = Field(0, ge=0)
    previous_bookings_not_canceled: int = Field(0, ge=0)
    days_in_waiting_list: int = Field(0, ge=0)
    adr: float = Field(100.0, ge=0)
    total_of_special_requests: int = Field(0, ge=0)


def to_frame(bookings: list[Booking]) -> pd.DataFrame:
    df = pd.DataFrame([b.model_dump() for b in bookings])
    arrival = pd.to_datetime(df["arrival_date"])
    df["lead_time"] = (arrival - pd.to_datetime(df["booking_date"])).dt.days.clip(lower=0)
    df["arrival_month"] = arrival.dt.month
    df["arrival_dow"] = arrival.dt.dayofweek
    df["total_nights"] = df["stays_in_weekend_nights"] + df["stays_in_week_nights"]
    df["total_guests"] = df["adults"] + df["children"] + df["babies"]
    df["weekend_share"] = (df["stays_in_weekend_nights"] / df["total_nights"].clip(lower=1)).where(df["total_nights"] > 0, 0)
    df["is_family"] = ((df["children"] + df["babies"]) > 0).astype(int)
    for c in ("has_company", "is_repeated_guest"):
        df[c] = df[c].astype(int)
    return df
