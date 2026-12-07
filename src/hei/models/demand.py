"""Daily demand (rooms sold) and ADR forecasts per hotel, 7, 14 and 30 days ahead.

For each stay night d and horizon h, only information available on d - h is used:
rooms on the books at d - h and d - h - 7, past actuals up to d - h - 1 and the calendar.
Train: nights Oct 2015 - Dec 2016, test: nights Jan - Aug 2017.
"""
from __future__ import annotations

import json
import math

import holidays
import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from hei.config import FIGURES, METRICS, SEED
from hei.data.bookings import load_bookings
from hei.data.otb import HORIZONS, PACE_LAG, build_daily
from hei.viz import style
from hei.viz.style import SERIES, TEXT_2

TEST_START = pd.Timestamp("2017-01-01")
PT_HOLIDAYS = holidays.Portugal(years=range(2015, 2018))  # both hotels are in Portugal
LGBM_PARAMS = dict(n_estimators=400, learning_rate=0.03, num_leaves=15, min_child_samples=20,
                   subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=SEED, verbose=-1)


def add_calendar(d: pd.DataFrame) -> pd.DataFrame:
    d = d.copy()
    d["dow"] = d["night"].dt.dayofweek
    d["month"] = d["night"].dt.month
    d["day_of_year"] = d["night"].dt.dayofyear
    hol = pd.to_datetime(sorted(PT_HOLIDAYS))
    d["is_holiday"] = d["night"].isin(hol).astype(int)
    # distance to the closest public holiday (long weekends, bridges)
    diff = np.abs(d["night"].values[:, None] - hol.values[None, :]).min(axis=1)
    d["days_to_holiday"] = (diff / np.timedelta64(1, "D")).clip(max=30)
    d["hotel_code"] = (d["hotel"] == "City Hotel").astype(int)
    return d


def features_for_horizon(daily: pd.DataFrame, h: int) -> pd.DataFrame:
    d = add_calendar(daily)
    out = []
    for _, g in d.groupby("hotel"):
        g = g.set_index("night").asfreq("D")
        g["hotel"] = g["hotel"].ffill()
        k = math.ceil((h + 1) / 7)
        # latest known actual for the same weekday
        g["same_dow_last_known"] = g["rooms"].shift(7 * k)
        # mean of the last 7 actual nights known at forecast time
        g["last7_mean"] = g["rooms"].shift(h + 1).rolling(7, min_periods=4).mean()
        g["adr_last7_mean"] = g["adr"].shift(h + 1).rolling(7, min_periods=4).mean()
        out.append(g.reset_index())
    d = pd.concat(out).dropna(subset=["rooms"])
    d["otb"] = d[f"otb_{h}"]
    d["otb_adr"] = d[f"otb_adr_{h}"]
    d["pace"] = d[f"otb_{h}"] - d[f"otb_{h + PACE_LAG}"]
    d["horizon"] = h
    return d


FEATURES = ["hotel_code", "otb", "pace", "otb_adr", "same_dow_last_known", "last7_mean",
            "adr_last7_mean", "dow", "month", "day_of_year", "is_holiday", "days_to_holiday"]


def wape(y, p):
    return float(np.abs(y - p).sum() / np.abs(y).sum())


def evaluate(test: pd.DataFrame, cols: dict, target: str) -> dict:
    return {name: {"mae": float(np.mean(np.abs(test[target] - test[c]))), "wape": wape(test[target], test[c])}
            for name, c in cols.items()}


def run_horizon(daily, h):
    d = features_for_horizon(daily, h)
    train, test = d[d["night"] < TEST_START].copy(), d[d["night"] >= TEST_START].copy()

    # rooms
    test["naive"] = test["same_dow_last_known"]
    pickup = (train.assign(p=train["rooms"] - train["otb"]).groupby(["hotel", "dow"])["p"].mean()
              .rename("avg_pickup").reset_index())
    test = test.merge(pickup, on=["hotel", "dow"], how="left")
    test["pickup"] = test["otb"] + test["avg_pickup"]
    m = lgb.LGBMRegressor(**LGBM_PARAMS).fit(train[FEATURES], train["rooms"] - train["otb"])
    test["lgbm"] = test["otb"] + m.predict(test[FEATURES])
    rooms = evaluate(test, {"seasonal_naive": "naive", "pickup": "pickup", "lightgbm": "lgbm"}, "rooms")

    # ADR
    test["adr_otb"] = test["otb_adr"]
    ma = lgb.LGBMRegressor(**LGBM_PARAMS).fit(train[FEATURES], train["adr"] - train["otb_adr"])
    test["adr_lgbm"] = test["otb_adr"] + ma.predict(test[FEATURES])
    adr = evaluate(test, {"otb_adr": "adr_otb", "lightgbm": "adr_lgbm"}, "adr")
    imp = pd.Series(m.feature_importances_, index=FEATURES).sort_values(ascending=False)
    return test, {"rooms": rooms, "adr": adr}, imp


def plot_forecast(test, h):
    fig, axes = plt.subplots(2, 1, figsize=(14, 7), sharex=True)
    for ax, (hotel, g) in zip(axes, test.groupby("hotel")):
        g = g.sort_values("night")
        ax.plot(g["night"], g["rooms"], color="#9c9c9c", lw=1.5, label="Actual")
        ax.plot(g["night"], g["otb"], color=SERIES[1], lw=1.2, label=f"On the books {h} days before")
        ax.plot(g["night"], g["lgbm"], color=SERIES[0], lw=1.8, label="LightGBM forecast")
        ax.set_title(f"{hotel}: rooms sold per night, forecast made {h} days ahead (2017)")
        ax.set_ylabel("Rooms")
    axes[0].legend(loc="lower right", ncol=3)
    fig.tight_layout()
    style.save(fig, FIGURES / "10_demand_forecast.png")


def plot_errors(results):
    rows = [(h, name, v["wape"]) for h, r in results.items() for name, v in r["rooms"].items()]
    e = pd.DataFrame(rows, columns=["h", "model", "wape"]).pivot(index="h", columns="model", values="wape")
    e = e[["seasonal_naive", "pickup", "lightgbm"]]
    labels = {"seasonal_naive": "Seasonal naive", "pickup": "Pickup model", "lightgbm": "LightGBM"}
    fig, ax = plt.subplots(figsize=(8, 4))
    w = 0.25
    x = np.arange(len(e.index))
    for i, (col, c) in enumerate(zip(e.columns, SERIES)):
        bars = ax.bar(x + (i - 1) * w, e[col], width=w - 0.02, color=c, label=labels[col])
        for b in bars:
            ax.annotate(f"{b.get_height():.1%}", (b.get_x() + b.get_width() / 2, b.get_height()),
                        xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8, color=TEXT_2)
    ax.set_xticks(x, [f"{h} days ahead" for h in e.index])
    ax.yaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(1))
    ax.set_title("Forecast error (WAPE) on 2017 nights, lower is better")
    ax.set_ylim(0, e.values.max() * 1.3)
    ax.legend(loc="upper center", ncol=3)
    style.save(fig, FIGURES / "11_demand_forecast_error.png")


def main():
    style.apply()
    daily = build_daily(load_bookings(), horizons=sorted(set(HORIZONS) | {h + PACE_LAG for h in HORIZONS}))
    results, imps = {}, {}
    for h in HORIZONS:
        test, res, imp = run_horizon(daily, h)
        results[h] = res
        imps[h] = imp
        if h == 14:
            plot_forecast(test, h)
    plot_errors(results)
    (METRICS / "demand_forecast.json").write_text(json.dumps(
        {f"h{h}": r for h, r in results.items()}, indent=2))
    for h, r in results.items():
        print(f"h={h:>2}  rooms WAPE: " + "  ".join(f"{k} {v['wape']:.3f}" for k, v in r["rooms"].items())
              + "  | ADR MAE: " + "  ".join(f"{k} {v['mae']:.2f}" for k, v in r["adr"].items()))
    print(imps[14].head(6))


if __name__ == "__main__":
    main()
