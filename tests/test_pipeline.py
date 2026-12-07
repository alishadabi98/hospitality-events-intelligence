import numpy as np
import pandas as pd
import pytest

from hei.data.bookings import LEAKY_COLUMNS, clean
from hei.data.synthetic import ARMENIAN_HOLIDAYS, generate_elearning, generate_events
from hei.models.cancellation import FEATURES, business_value


def _toy_bookings():
    return pd.DataFrame({
        "hotel": ["City Hotel", "Resort Hotel", "City Hotel"], "is_canceled": [0, 1, 0],
        "lead_time": [10, 200, 5], "arrival_date_year": [2016] * 3,
        "arrival_date_month": ["July", "August", "July"], "arrival_date_week_number": [27, 32, 27],
        "arrival_date_day_of_month": [1, 5, 2], "stays_in_weekend_nights": [1, 2, 0],
        "stays_in_week_nights": [2, 5, 0], "adults": [2, 2, 0], "children": [np.nan, 1, 0],
        "babies": [0, 0, 0], "country": ["PRT", None, "GBR"], "agent": [9, np.nan, 1],
        "company": [np.nan, 40, np.nan], "adr": [100.0, 80.0, 0.0],
    })


def test_clean_removes_zero_guest_rows_and_derives_columns():
    out = clean(_toy_bookings())
    assert len(out) == 2
    assert out["total_nights"].tolist() == [3, 7]
    assert out.loc[0, "revenue"] == 300 and out.loc[1, "revenue"] == 0
    assert out["country"].isna().sum() == 0


def test_no_leaky_features_used():
    assert not set(LEAKY_COLUMNS) & set(FEATURES)


def test_business_value_threshold_extremes():
    y = np.array([1, 0, 1, 0]); p = np.array([0.9, 0.8, 0.2, 0.1]); v = np.ones(4) * 100
    bv = business_value(y, p, v, thresholds=np.array([0.5, 0.99]))
    assert bv.loc[1, "net_value_eur"] == 0          # nothing flagged
    assert bv.loc[0, "net_value_eur"] == pytest.approx(60 - 120)


def test_synthetic_events_are_reproducible_and_valid():
    a = generate_events(start="2023-01-01", end="2023-12-31")
    b = generate_events(start="2023-01-01", end="2023-12-31")
    pd.testing.assert_frame_equal(a, b)
    d = pd.to_datetime(a["event_date"])
    assert not any((m, dd) in ARMENIAN_HOLIDAYS for m, dd in zip(d.dt.month, d.dt.day))
    assert (a["actual_attendees"] <= a["registered_attendees"]).all()


def test_synthetic_elearning_consistency():
    courses, learners, enr = generate_elearning(n_learners=300)
    assert set(enr["course_id"]) <= set(courses["course_id"])
    assert (enr["completed"] + enr["dropped_out"] == 1).all()
    assert enr.loc[enr.completed == 1, "final_score"].notna().all()


def test_on_the_books_counts_only_known_bookings():
    from hei.data.otb import build_daily
    b = pd.DataFrame({
        "hotel": ["City Hotel"] * 3, "is_canceled": [0, 1, 0],
        "arrival_date": pd.to_datetime(["2016-05-20"] * 3), "total_nights": [1, 1, 1],
        "booking_date": pd.to_datetime(["2016-04-01", "2016-04-01", "2016-05-15"]),
        "reservation_status_date": ["2016-05-21", "2016-05-01", "2016-05-21"], "adr": [100.0, 80.0, 120.0],
    })
    d = build_daily(b, horizons=[7, 30], start="2016-05-01", end="2016-05-31").iloc[0]
    assert d["rooms"] == 2                 # the cancelled booking did not stay
    assert d["otb_30"] == 2                # both early bookings, cancellation still in the future
    assert d["otb_7"] == 1                 # cancelled by then, late booking not made yet


def test_segment_names_are_unique():
    from hei.models.segmentation import name_segments
    p = pd.DataFrame({
        "repeat_share": [0.9, 0, 0, 0, 0, 0], "weekend_share": [0.2, 0.8, 0.1, 0.2, 0.2, 0.2],
        "median_lead_time": [3, 30, 5, 60, 150, 70], "family_share": [0, 0, 0, 1, 0, 0],
    })
    names = name_segments(p)
    assert len(set(names.values())) == 6
    assert names[3] == "Families" and names[4] == "Early planners"


def test_dropout_features_have_no_leakage():
    from hei.models.dropout import CATEGORICAL, LEAKY, NUMERIC
    assert not set(LEAKY) & set(CATEGORICAL + NUMERIC)
