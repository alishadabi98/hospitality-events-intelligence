"""E-learning dropout model (simulated data).

Uses only what is known after the learner's first week in a course, so the
platform can still contact learners who are at risk. Test set = enrollments from 2025.
Note: the data comes from my own generator, so the model can at best recover the
rules written in hei.data.synthetic. The point here is the workflow.
"""
import json

import lightgbm as lgb
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd
import shap
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from hei.config import FIGURES, METRICS, SEED, SYNTHETIC
from hei.viz import style
from hei.viz.style import SERIES, TEXT_2

TARGET = "dropped_out"
CATEGORICAL = ["payment_type", "category", "level", "job_role", "primary_device", "employer_type", "country"]
NUMERIC = ["days_to_first_login", "logins_first_week", "avg_session_minutes_first_week",
           "first_quiz_score", "forum_posts_first_week", "duration_hours", "n_modules",
           "price_usd", "experience_years", "age"]
# known only at the end of the course
LEAKY = ["modules_completed", "completed", "final_score", "satisfaction_rating"]
TEST_START = "2025-01-01"


def load() -> pd.DataFrame:
    enr = pd.read_csv(SYNTHETIC / "elearning_enrollments.csv", parse_dates=["enroll_date"])
    courses = pd.read_csv(SYNTHETIC / "elearning_courses.csv")
    learners = pd.read_csv(SYNTHETIC / "elearning_learners.csv")
    return enr.merge(courses, on="course_id").merge(learners, on="learner_id")


def capture_at_top(y, p, share):
    """Share of all dropouts found if we contact the top `share` of learners by risk."""
    n = int(len(p) * share)
    top = np.argsort(-p)[:n]
    return float(y[top].sum() / y.sum())


def main():
    style.apply()
    d = load()
    train, test = d[d.enroll_date < TEST_START], d[d.enroll_date >= TEST_START]
    Xtr, Xte = train[CATEGORICAL + NUMERIC].copy(), test[CATEGORICAL + NUMERIC].copy()
    ytr, yte = train[TARGET].values, test[TARGET].values

    lr = Pipeline([("pre", ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
                                               ("num", StandardScaler(), NUMERIC)])),
                   ("clf", LogisticRegression(max_iter=2000))]).fit(Xtr, ytr)
    p_lr = lr.predict_proba(Xte)[:, 1]

    for c in CATEGORICAL:
        Xtr[c] = Xtr[c].astype("category")
        Xte[c] = pd.Categorical(Xte[c], categories=Xtr[c].cat.categories)
    gbm = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=30,
                             subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                             random_state=SEED, verbose=-1).fit(Xtr, ytr)
    p_gbm = gbm.predict_proba(Xte)[:, 1]

    res = {"n_train": int(len(ytr)), "n_test": int(len(yte)), "test_dropout_rate": float(yte.mean())}
    for name, p in [("logistic_regression", p_lr), ("lightgbm", p_gbm)]:
        res[name] = {"roc_auc": roc_auc_score(yte, p), "pr_auc": average_precision_score(yte, p),
                     "dropouts_found_in_top_20pct": capture_at_top(yte, p, 0.2),
                     "dropouts_found_in_top_30pct": capture_at_top(yte, p, 0.3)}

    # capture curve
    shares = np.linspace(0.05, 1, 20)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for (name, p), c in zip([("Logistic regression", p_lr), ("LightGBM", p_gbm)], SERIES):
        ax.plot(shares, [capture_at_top(yte, p, s) for s in shares], color=c, label=name)
    ax.plot([0, 1], [0, 1], ls="--", color="#bbbbbb", lw=1, label="Random")
    ax.xaxis.set_major_formatter(mtick.PercentFormatter(1)); ax.yaxis.set_major_formatter(mtick.PercentFormatter(1))
    ax.set(xlabel="Learners contacted (highest risk first)", ylabel="Share of all dropouts reached",
           title="Who to contact after week 1 (2025 enrollments, synthetic)")
    top = res["logistic_regression"]["dropouts_found_in_top_30pct"]
    ax.annotate(f"top 30% -> {top:.0%} of dropouts", (0.3, top), xytext=(15, -25),
                textcoords="offset points", fontsize=9, color=TEXT_2)
    ax.legend(loc="lower right")
    style.save(fig, FIGURES / "13_dropout_capture.png")

    sample = Xte.sample(min(1500, len(Xte)), random_state=SEED)
    sv = shap.TreeExplainer(gbm).shap_values(sample)
    sv = sv[1] if isinstance(sv, list) else sv
    plt.figure()
    shap.summary_plot(sv, sample, max_display=12, show=False, plot_size=(9, 5.5))
    plt.title("SHAP: dropout risk (synthetic data)", loc="left", fontweight="bold")
    plt.savefig(FIGURES / "14_dropout_shap.png", bbox_inches="tight", dpi=150)
    plt.close("all")
    res["top_features_mean_abs_shap"] = (pd.Series(np.abs(sv).mean(0), index=sample.columns)
                                         .sort_values(ascending=False).head(8).round(4).to_dict())
    (METRICS / "dropout_model.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
