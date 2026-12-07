"""Cancellation model: logistic regression baseline and LightGBM.

Only columns known at booking time are used. Data is split by arrival date
(test = 2017) and the decision threshold comes from a simple overbooking cost model.
"""
from __future__ import annotations

import json

import joblib
import lightgbm as lgb
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd
import shap
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, f1_score,
                             precision_recall_curve, precision_score, recall_score,
                             roc_auc_score, roc_curve)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from hei.config import FIGURES, METRICS, MODELS, SEED
from hei.data.bookings import load_bookings
from hei.viz import style
from hei.viz.style import SERIES, TEXT_2

TARGET = "is_canceled"
MODEL_FILE = MODELS / "cancellation_lgbm.joblib"
CATEGORICAL = ["hotel", "meal", "market_segment", "distribution_channel",
               "reserved_room_type", "deposit_type", "customer_type", "agent"]
# week number / day-of-month are deliberately excluded: with ~1 year of training history
# they let the model memorise calendar quirks of a single year and hurt future performance.
NUMERIC = ["lead_time", "arrival_month", "arrival_dow",
           "stays_in_weekend_nights", "stays_in_week_nights", "total_nights",
           "weekend_share", "adults", "children", "babies", "total_guests", "is_family",
           "is_repeated_guest", "previous_cancellations", "previous_bookings_not_canceled",
           "has_company", "days_in_waiting_list", "adr", "total_of_special_requests"]
FEATURES = CATEGORICAL + NUMERIC

# Overbooking economics (assumptions, EUR, as share of the booking's room revenue)
RESALE_RATE = 0.60   # share of a cancelled booking's value recovered when we resell the room
WALK_COST = 1.20     # cost of "walking" a guest who did show up (relocation + compensation + goodwill)


def prepare(df: pd.DataFrame, top_k: dict | None = None):
    """Collapse rare categories (fit on train only) and cast to category dtype."""
    X = df[FEATURES].copy()
    if top_k is None:
        top_k = {"agent": X["agent"].value_counts().index[:30].tolist()}
    for c, keep in top_k.items():
        X[c] = X[c].where(X[c].isin(keep), "other")
    for c in CATEGORICAL:
        X[c] = X[c].astype(str).astype("category")
    return X, top_k


def score(bundle: dict, df: pd.DataFrame) -> np.ndarray:
    """Cancellation probability for new bookings, using a saved model bundle."""
    X, _ = prepare(df, bundle["top_k"])
    for c in CATEGORICAL:
        X[c] = pd.Categorical(X[c].astype(str), categories=bundle["categories"][c])
    return bundle["model"].predict_proba(X[bundle["features"]])[:, 1]


def temporal_split(df):
    train = df[df.arrival_date < "2016-07-01"]
    valid = df[(df.arrival_date >= "2016-07-01") & (df.arrival_date < "2017-01-01")]
    test = df[df.arrival_date >= "2017-01-01"]
    return train, valid, test


def metrics(y, p, thr=0.5) -> dict:
    yhat = (p >= thr).astype(int)
    return dict(roc_auc=roc_auc_score(y, p), pr_auc=average_precision_score(y, p),
                brier=brier_score_loss(y, p), f1=f1_score(y, yhat),
                precision=precision_score(y, yhat), recall=recall_score(y, yhat), threshold=thr)


def business_value(y, p, booking_value, thresholds=np.linspace(0.05, 0.95, 91)):
    """Net value of overbooking against every booking flagged as 'will cancel'."""
    rows = []
    for t in thresholds:
        flag = p >= t
        gain = (flag & (y == 1)) * booking_value * RESALE_RATE
        loss = (flag & (y == 0)) * booking_value * WALK_COST
        rows.append((t, gain.sum() - loss.sum(), flag.mean()))
    return pd.DataFrame(rows, columns=["threshold", "net_value_eur", "flagged_share"])


def train_baseline(Xtr, ytr):
    pre = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=20), CATEGORICAL),
        ("num", StandardScaler(), NUMERIC)])
    model = Pipeline([("pre", pre), ("clf", LogisticRegression(max_iter=2000, C=0.5))])
    return model.fit(Xtr, ytr)


LGBM_BASE = dict(learning_rate=0.03, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                 reg_lambda=5.0, cat_smooth=50, min_data_per_group=200, random_state=SEED, verbose=-1)
LGBM_GRID = [dict(num_leaves=nl, min_child_samples=mcs, n_estimators=n)
             for nl, mcs in [(15, 200), (31, 100), (63, 50)] for n in (100, 300, 600, 1200)]


def tune_lgbm(Xtr, ytr, Xva, yva):
    """Select hyper-parameters on a *temporal* validation window (H2 2016)."""
    scores = []
    for params in LGBM_GRID:
        m = lgb.LGBMClassifier(**LGBM_BASE, **params).fit(Xtr, ytr)
        scores.append({**params, "valid_auc": roc_auc_score(yva, m.predict_proba(Xva)[:, 1])})
    scores = pd.DataFrame(scores).sort_values("valid_auc", ascending=False)
    best = scores.iloc[0][["num_leaves", "min_child_samples", "n_estimators"]].astype(int).to_dict()
    return best, scores


def train_lgbm(X, y, params):
    return lgb.LGBMClassifier(**LGBM_BASE, **params).fit(X, y)


def random_split_auc(df) -> float:
    """What a naive random split would report (for comparison only: it leaks the future)."""
    from sklearn.model_selection import train_test_split
    a, b = train_test_split(df, test_size=0.25, random_state=SEED, stratify=df[TARGET])
    Xa, k = prepare(a)
    Xb, _ = prepare(b, k)
    for c in CATEGORICAL:
        Xb[c] = pd.Categorical(Xb[c].astype(str), categories=Xa[c].cat.categories)
    m = lgb.LGBMClassifier(**LGBM_BASE, num_leaves=63, min_child_samples=40, n_estimators=1500).fit(Xa, a[TARGET])
    return roc_auc_score(b[TARGET], m.predict_proba(Xb)[:, 1])


def plot_evaluation(y, preds: dict, bv: pd.DataFrame, best_t: float):
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.4))
    for (name, p), c in zip(preds.items(), SERIES):
        fpr, tpr, _ = roc_curve(y, p)
        axes[0].plot(fpr, tpr, color=c, label=f"{name} (AUC {roc_auc_score(y, p):.3f})")
        pr, rc, _ = precision_recall_curve(y, p)
        axes[1].plot(rc, pr, color=c, label=f"{name} (AP {average_precision_score(y, p):.3f})")
    axes[0].plot([0, 1], [0, 1], ls="--", color="#bbbbbb", lw=1)
    axes[0].set(title="ROC curve (2017 hold-out)", xlabel="False positive rate", ylabel="True positive rate")
    axes[1].set(title="Precision-recall (2017 hold-out)", xlabel="Recall", ylabel="Precision")
    axes[0].legend(loc="lower right"); axes[1].legend(loc="lower left")
    axes[2].plot(bv.threshold, bv.net_value_eur / 1e6, color=SERIES[0])
    best = bv.loc[bv.threshold.sub(best_t).abs().idxmin()]
    axes[2].scatter([best.threshold], [best.net_value_eur / 1e6], s=60, color=SERIES[0], zorder=3,
                    edgecolor="white", linewidth=2)
    axes[2].annotate(f"best threshold {best.threshold:.2f}\nnet value €{best.net_value_eur / 1e6:.2f}M",
                     (best.threshold, best.net_value_eur / 1e6), xytext=(-10, -50),
                     textcoords="offset points", color=TEXT_2, fontsize=9)
    axes[2].axhline(0, color="#999999", lw=1)
    axes[2].set(title="Overbooking value vs. decision threshold", xlabel="Threshold",
                ylabel="Net value (EUR, millions)")
    fig.tight_layout()
    style.save(fig, FIGURES / "07_cancellation_model_eval.png")

    fig, ax = plt.subplots(figsize=(5.5, 4.4))
    for (name, p), c in zip(preds.items(), SERIES):
        frac, mean_p = calibration_curve(y, p, n_bins=10)
        ax.plot(mean_p, frac, marker="o", ms=5, color=c, label=name)
    ax.plot([0, 1], [0, 1], ls="--", color="#bbbbbb", lw=1)
    ax.set(title="Calibration (2017 hold-out)", xlabel="Predicted probability", ylabel="Observed rate")
    ax.legend()
    style.save(fig, FIGURES / "08_calibration.png")


def plot_shap(model, X):
    sample = X.sample(3000, random_state=SEED)
    explainer = shap.TreeExplainer(model)
    sv = explainer.shap_values(sample)
    sv = sv[1] if isinstance(sv, list) else sv
    plt.figure()
    shap.summary_plot(sv, sample, max_display=15, show=False, plot_size=(9, 6))
    plt.title("SHAP: what drives cancellation risk", loc="left", fontweight="bold")
    plt.savefig(FIGURES / "09_shap_summary.png", bbox_inches="tight", dpi=150)
    plt.close("all")
    imp = pd.Series(np.abs(sv).mean(0), index=sample.columns).sort_values(ascending=False)
    return imp


def main():
    style.apply()
    df = load_bookings()
    train, valid, test = temporal_split(df)
    Xtr, top_k = prepare(train)
    Xva, _ = prepare(valid, top_k)
    Xte, _ = prepare(test, top_k)
    # align category levels with training data
    for c in CATEGORICAL:
        cats = Xtr[c].cat.categories
        Xva[c] = pd.Categorical(Xva[c].astype(str), categories=cats)
        Xte[c] = pd.Categorical(Xte[c].astype(str), categories=cats)
    ytr, yva, yte = train[TARGET].values, valid[TARGET].values, test[TARGET].values
    print(f"train {len(Xtr):,} | valid {len(Xva):,} | test {len(Xte):,}")

    base = train_baseline(pd.concat([Xtr, Xva]).astype({c: str for c in CATEGORICAL}),
                          np.r_[ytr, yva])
    p_base = base.predict_proba(Xte.astype({c: str for c in CATEGORICAL}))[:, 1]

    best_params, grid = tune_lgbm(Xtr, ytr, Xva, yva)
    grid.round(4).to_csv(METRICS / "cancellation_lgbm_grid.csv", index=False)
    print("best params (temporal validation):", best_params)
    lgbm = train_lgbm(pd.concat([Xtr, Xva]), np.r_[ytr, yva], best_params)
    p_lgbm = lgbm.predict_proba(Xte)[:, 1]

    value = (test["adr"] * test["total_nights"].clip(lower=1)).values
    bv = business_value(yte, p_lgbm, value)
    best_t = round(float(bv.loc[bv.net_value_eur.idxmax(), "threshold"]), 2)

    results = {
        "split": {"train": "arrivals 2015-07 to 2016-06", "valid": "2016-07 to 2016-12",
                  "final_fit": "train + valid", "test": "2017-01 to 2017-08", "n_test": int(len(yte)),
                  "test_cancellation_rate": float(yte.mean())},
        "logistic_regression": metrics(yte, p_base),
        "lightgbm@0.5": metrics(yte, p_lgbm),
        "lightgbm@business_threshold": metrics(yte, p_lgbm, best_t),
        "business": {
            "assumptions": {"resale_rate": RESALE_RATE, "walk_cost": WALK_COST},
            "best_threshold": best_t,
            "net_value_eur_on_test": float(bv.net_value_eur.max()),
            "share_of_bookings_flagged": float(bv.loc[bv.net_value_eur.idxmax(), "flagged_share"]),
        },
        "lightgbm_params": best_params,
        "naive_random_split_auc": float(random_split_auc(df)),
    }
    plot_evaluation(yte, {"LightGBM": p_lgbm, "Logistic regression": p_base}, bv, best_t)
    imp = plot_shap(lgbm, Xte)
    results["top_features_mean_abs_shap"] = imp.head(10).round(4).to_dict()

    (METRICS / "cancellation_model.json").write_text(json.dumps(results, indent=2, default=float))
    categories = {c: list(Xtr[c].cat.categories) for c in CATEGORICAL}
    joblib.dump({"model": lgbm, "top_k": top_k, "categories": categories, "features": FEATURES,
                 "threshold": best_t}, MODEL_FILE)
    print(json.dumps({k: v for k, v in results.items() if k != "top_features_mean_abs_shap"},
                     indent=2, default=lambda x: round(float(x), 4)))
    print(imp.head(10))


if __name__ == "__main__":
    main()
