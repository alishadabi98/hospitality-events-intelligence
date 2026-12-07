import numpy as np
from fastapi.testclient import TestClient

import app.api as api
from hei.serving import Booking, to_frame


class FakeModel:
    def predict_proba(self, X):
        p = (X["lead_time"].to_numpy() > 100).astype(float) * 0.8 + 0.1
        return np.c_[1 - p, p]


def fake_bundle():
    from hei.models.cancellation import CATEGORICAL, FEATURES
    return {"model": FakeModel(), "top_k": {"agent": ["9"]}, "threshold": 0.5, "features": FEATURES,
            "categories": {c: [] for c in CATEGORICAL}}


def test_to_frame_derives_features():
    b = Booking(arrival_date="2017-06-10", booking_date="2017-05-01",
                stays_in_weekend_nights=2, stays_in_week_nights=3, children=1)
    row = to_frame([b]).iloc[0]
    assert row["lead_time"] == 40
    assert row["total_nights"] == 5 and row["weekend_share"] == 0.4
    assert row["arrival_month"] == 6 and row["is_family"] == 1


def test_predict_endpoint(monkeypatch):
    monkeypatch.setattr(api, "_bundle", fake_bundle())
    client = TestClient(api.app)
    b = {"arrival_date": "2017-08-10", "booking_date": "2017-01-01"}
    late = {**b, "booking_date": "2017-08-01"}
    out = client.post("/predict", json=[b, late]).json()
    assert out[0]["overbook"] is True and out[1]["overbook"] is False
    assert client.post("/predict", json=[]).status_code == 422
