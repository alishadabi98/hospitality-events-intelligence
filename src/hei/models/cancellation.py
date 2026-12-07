"""Cancellation model: logistic regression baseline and LightGBM.

Only columns known at booking time are used. Data is split by arrival date
(test = 2017) and the decision threshold comes from a simple overbooking cost model.
"""
import json

import joblib
import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from hei.config import FIGURES, METRICS, MODELS, SEED
from hei.data.bookings import load_bookings
from hei.viz import style
from hei.viz.style import SERIES

TARGET = "is_canceled"
MODEL_FILE = MODELS / "cancellation_lgbm.joblib"

CATEGORICAL = ["hotel", "meal", "market_segment", "distribution_channel",
               "reserved_room_type", "deposit_type", "customer_type", "agent"]
# I left out week number and day of month: with only one year of training data
# the model just memorised the calendar of that year.
NUMERIC = ["lead_time", "arrival_month", "arrival_dow",
           "stays_in_weekend_nights", "stays_in_week_nights", "total_nights",
           "weekend_share", "adults", "children", "babies", "total_guests", "is_family",
           "is_repeated_guest", "previous_cancellations", "previous_bookings_not_canceled",
           "has_company", "days_in_waiting_list", "adr", "total_of_special_requests"]
FEATURES = CATEGORICAL + NUMERIC

# Overbooking assumptions, as a share of the booking's room revenue
RESALE_RATE = 0.60  # recovered when a flagged booking really cancels and the room is resold
WALK_COST = 1.20    # cost of relocating a flagged guest who shows up after all


def prepare(df, top_agents=None):
    """Select features, group rare agents into 'other' and make categories."""
    X = df[FEATURES].copy()
    if top_agents is None:
        top_agents = X["agent"].value_counts().index[:30].tolist()
    X["agent"] = X["agent"].where(X["agent"].isin(top_agents), "other")
    for c in CATEGORICAL:
        X[c] = X[c].astype(str).astype("category")
    return X, top_agents


def align_categories(X, categories):
    """Use the training categories, so unseen values become missing."""
    X = X.copy()
    for c in CATEGORICAL:
        X[c] = pd.Categorical(X[c].astype(str), categories=categories[c])
    return X


def score(bundle, df):
    """Cancellation probability for new bookings, using the saved model."""
    X, _ = prepare(df, bundle["top_agents"])
    X = align_categories(X, bundle["categories"])
    return bundle["model"].predict_proba(X)[:, 1]


def temporal_split(df):
    train = df[df.arrival_date < "2016-07-01"]
    valid = df[(df.arrival_date >= "2016-07-01") & (df.arrival_date < "2017-01-01")]
    test = df[df.arrival_date >= "2017-01-01"]
    return train, valid, test


def metrics(y, p, threshold=0.5):
    pred = (p >= threshold).astype(int)
    return {"roc_auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p),
            "brier": brier_score_loss(y, p), "precision": precision_score(y, pred),
            "recall": recall_score(y, pred), "threshold": threshold}


def business_value(y, p, booking_value):
    """Net value of overbooking every booking above the threshold, for many thresholds."""
    rows = []
    for t in np.arange(0.05, 0.96, 0.01):
        flagged = p >= t
        gain = booking_value[flagged & (y == 1)].sum() * RESALE_RATE
        loss = booking_value[flagged & (y == 0)].sum() * WALK_COST
        rows.append({"threshold": round(t, 2), "net_value_eur": gain - loss, "flagged_share": flagged.mean()})
    return pd.DataFrame(rows)


def logistic_baseline():
    pre = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=20), CATEGORICAL),
        ("num", StandardScaler(), NUMERIC)])
    return Pipeline([("pre", pre), ("clf", LogisticRegression(max_iter=2000))])


def lightgbm(num_leaves, n_estimators):
    return lgb.LGBMClassifier(num_leaves=num_leaves, n_estimators=n_estimators, learning_rate=0.05,
                              min_child_samples=100, random_state=SEED, verbose=-1)


def tune_lightgbm(Xtr, ytr, Xva, yva):
    """Small grid search on the validation period (second half of 2016)."""
    rows = []
    for num_leaves in (15, 31, 63):
        for n_estimators in (100, 300, 600):
            m = lightgbm(num_leaves, n_estimators).fit(Xtr, ytr)
            auc = roc_auc_score(yva, m.predict_proba(Xva)[:, 1])
            rows.append({"num_leaves": num_leaves, "n_estimators": n_estimators, "valid_auc": auc})
    grid = pd.DataFrame(rows).sort_values("valid_auc", ascending=False)
    best = grid.iloc[0]
    return int(best.num_leaves), int(best.n_estimators), grid


def random_split_auc(df, num_leaves, n_estimators):
    """Score with a random 75/25 split, only to compare with the time split."""
    a, b = train_test_split(df, test_size=0.25, random_state=SEED, stratify=df[TARGET])
    Xa, agents = prepare(a)
    Xb, _ = prepare(b, agents)
    Xb = align_categories(Xb, {c: Xa[c].cat.categories for c in CATEGORICAL})
    m = lightgbm(num_leaves, n_estimators).fit(Xa, a[TARGET])
    return roc_auc_score(b[TARGET], m.predict_proba(Xb)[:, 1])


def plot_evaluation(y, preds, bv, best_t):
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.4))
    for (name, p), color in zip(preds.items(), SERIES):
        fpr, tpr, _ = roc_curve(y, p)
        axes[0].plot(fpr, tpr, color=color, label=f"{name} (AUC {roc_auc_score(y, p):.3f})")
        prec, rec, _ = precision_recall_curve(y, p)
        axes[1].plot(rec, prec, color=color, label=f"{name} (AP {average_precision_score(y, p):.3f})")
    axes[0].plot([0, 1], [0, 1], ls="--", color="#bbbbbb", lw=1)
    axes[0].set(title="ROC curve (2017 test set)", xlabel="False positive rate", ylabel="True positive rate")
    axes[1].set(title="Precision-recall (2017 test set)", xlabel="Recall", ylabel="Precision")
    axes[0].legend(loc="lower right")
    axes[1].legend(loc="lower left")

    axes[2].plot(bv.threshold, bv.net_value_eur / 1e6, color=SERIES[0])
    best = bv[bv.threshold == best_t].iloc[0]
    axes[2].scatter(best.threshold, best.net_value_eur / 1e6, s=50, color=SERIES[0], zorder=3)
    axes[2].annotate(f"threshold {best_t:.2f}\n{best.net_value_eur / 1e6:.2f}M EUR",
                     (best.threshold, best.net_value_eur / 1e6), xytext=(-10, -45),
                     textcoords="offset points", fontsize=9)
    axes[2].axhline(0, color="#999999", lw=1)
    axes[2].set(title="Overbooking value by threshold", xlabel="Threshold", ylabel="Net value (M EUR)")
    fig.tight_layout()
    style.save(fig, FIGURES / "07_cancellation_model_eval.png")


def plot_shap(model, X):
    sample = X.sample(3000, random_state=SEED)
    values = shap.TreeExplainer(model).shap_values(sample)
    if isinstance(values, list):  # older shap versions return one array per class
        values = values[1]
    plt.figure()
    shap.summary_plot(values, sample, max_display=15, show=False, plot_size=(9, 6))
    plt.title("SHAP values for cancellation risk", loc="left", fontweight="bold")
    plt.savefig(FIGURES / "09_shap_summary.png", bbox_inches="tight", dpi=150)
    plt.close("all")
    return pd.Series(np.abs(values).mean(0), index=sample.columns).sort_values(ascending=False)


def main():
    style.apply()
    df = load_bookings()
    train, valid, test = temporal_split(df)
    Xtr, agents = prepare(train)
    categories = {c: list(Xtr[c].cat.categories) for c in CATEGORICAL}
    Xva = align_categories(prepare(valid, agents)[0], categories)
    Xte = align_categories(prepare(test, agents)[0], categories)
    ytr, yva, yte = train[TARGET].values, valid[TARGET].values, test[TARGET].values
    print(f"train {len(Xtr):,} | valid {len(Xva):,} | test {len(Xte):,}")

    # final models are trained on train + valid
    X_all, y_all = pd.concat([Xtr, Xva]), np.r_[ytr, yva]

    baseline = logistic_baseline().fit(X_all, y_all)
    p_lr = baseline.predict_proba(Xte)[:, 1]

    num_leaves, n_estimators, grid = tune_lightgbm(Xtr, ytr, Xva, yva)
    grid.round(4).to_csv(METRICS / "cancellation_lgbm_grid.csv", index=False)
    model = lightgbm(num_leaves, n_estimators).fit(X_all, y_all)
    p_gbm = model.predict_proba(Xte)[:, 1]

    booking_value = (test["adr"] * test["total_nights"].clip(lower=1)).values
    bv = business_value(yte, p_gbm, booking_value)
    best = bv.loc[bv.net_value_eur.idxmax()]

    results = {
        "test_bookings": int(len(yte)),
        "test_cancellation_rate": float(yte.mean()),
        "logistic_regression": metrics(yte, p_lr),
        "lightgbm": metrics(yte, p_gbm),
        "lightgbm_at_best_threshold": metrics(yte, p_gbm, best.threshold),
        "lightgbm_params": {"num_leaves": num_leaves, "n_estimators": n_estimators},
        "best_threshold": float(best.threshold),
        "share_flagged": float(best.flagged_share),
        "net_value_eur": float(best.net_value_eur),
        "random_split_auc": random_split_auc(df, num_leaves, n_estimators),
    }
    plot_evaluation(yte, {"LightGBM": p_gbm, "Logistic regression": p_lr}, bv, best.threshold)
    importance = plot_shap(model, Xte)
    results["top_features_mean_abs_shap"] = importance.head(10).round(4).to_dict()

    (METRICS / "cancellation_model.json").write_text(json.dumps(results, indent=2, default=float))
    joblib.dump({"model": model, "top_agents": agents, "categories": categories,
                 "threshold": float(best.threshold)}, MODEL_FILE)
    print(json.dumps(results, indent=2, default=float))


if __name__ == "__main__":
    main()
