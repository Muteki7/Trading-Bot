"""
walk_forward.py  -  Predict each day's lookback using only earlier data
=======================================================================
Every 63 trading days, trains a new SVM on all days whose 120-day label window
has already ended, then predicts the next 63 days.

    |------ training days ------|-- 120-day gap --|-- predict 63 days --|
                                                   ^ retrain

A prediction made at a day's close is first traded on the next day.

Run:     python svm/walk_forward.py      (after make_labels.py)
Writes:  data/svm/lookback_predictions.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import recall_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from strategy.svm_features import FEATURES, build_features
from svm.make_labels import HORIZON, LABELS_CSV

PREDICTIONS_CSV = ROOT / "data" / "svm" / "lookback_predictions.csv"
MIN_TRAIN_DAYS  = 504     # two years before the first prediction
STEP_DAYS       = 63      # retrain about once a quarter
FALLBACK        = 4       # used only if the training data has a single class

# Tuning: up to three 126-day validation blocks at the end of the training data
C_GRID          = (0.1, 1.0, 10.0, 100.0)
GAMMA_GRID      = ("scale", 0.01, 0.1, 1.0)
BLOCK_DAYS      = 126
MAX_BLOCKS      = 3
MIN_BLOCK_TRAIN = 252


def uniqueness_weights(days: np.ndarray, horizon: int) -> np.ndarray:
    """Lower weight for labels whose windows overlap many others. Mean is 1."""
    covering = np.zeros(days.max() + horizon + 2)
    np.add.at(covering, days + 1, 1)
    np.add.at(covering, days + horizon + 1, -1)
    covering = np.cumsum(covering)
    inverse  = np.r_[0.0, np.cumsum(1.0 / np.maximum(covering, 1))]
    weights  = (inverse[days + horizon + 1] - inverse[days + 1]) / horizon
    return weights / weights.mean()


def _fit(X, y, days, horizon, C, gamma):
    model = Pipeline([("scale", StandardScaler()),
                      ("svc", SVC(kernel="rbf", class_weight="balanced", C=C, gamma=gamma))])
    return model.fit(X[days], y[days].astype(int),
                     svc__sample_weight=uniqueness_weights(days, horizon))


def balanced_accuracy(truth, predicted) -> float:
    """Average recall over the classes that occur."""
    truth = np.asarray(truth, dtype=int)
    return recall_score(truth, predicted, labels=np.unique(truth), average="macro")


def _tune(X, y, train, first_day, last_day, horizon):
    """Pick C and gamma on the last blocks of the training period, with a gap."""
    blocks = []
    for k in range(MAX_BLOCKS):
        start = last_day - BLOCK_DAYS * (k + 1) + 1
        fit_last = start - horizon - 1            # these labels end before the block
        if fit_last - first_day + 1 < MIN_BLOCK_TRAIN:
            break
        fit_days = train[train <= fit_last]
        val_days = train[(train >= start) & (train < start + BLOCK_DAYS)]
        if len(val_days) and len(np.unique(y[fit_days])) > 1:
            blocks.append((fit_days, val_days))
    if not blocks:
        return 1.0, "scale", np.nan

    best = (-np.inf, None, None)
    for C in C_GRID:                              # ascending, so ties keep the smaller C
        for gamma in GAMMA_GRID:
            result = np.mean([
                balanced_accuracy(y[val], _fit(X, y, fit, horizon, C, gamma).predict(X[val]))
                for fit, val in blocks])
            if result > best[0] + 1e-9:
                best = (result, C, gamma)
    return best[1], best[2], best[0]


def _predict_step(X, y, first_day, retrain_day, end_day, horizon):
    """Train at the close of retrain_day; predict retrain_day to end_day - 1."""
    last_day = retrain_day - horizon              # label windows end by retrain_day
    days     = np.arange(first_day, last_day + 1)
    train    = days[~np.isnan(y[days])]
    todo     = np.arange(retrain_day, end_day)

    if len(np.unique(y[train])) < 2:
        C, gamma, cv, predicted = np.nan, "fallback", np.nan, np.full(len(todo), FALLBACK)
    else:
        C, gamma, cv = _tune(X, y, train, first_day, last_day, horizon)
        predicted    = _fit(X, y, train, horizon, C, gamma).predict(X[todo])

    return [{"day": d, "lookback": int(lb), "retrain_day": retrain_day,
             "last_train_day": int(train.max()) if len(train) else -1,
             "train_rows": len(train), "C": C, "gamma": gamma, "cv_score": cv}
            for d, lb in zip(todo, predicted)]


def walk_forward(df_daily, labels, horizon=HORIZON, min_train=MIN_TRAIN_DAYS,
                 step=STEP_DAYS, n_jobs=-2) -> pd.DataFrame:
    dates    = pd.to_datetime(df_daily["date"]).dt.normalize().reset_index(drop=True)
    features = build_features(df_daily)
    X = features[FEATURES].to_numpy(dtype=float)
    y = dates.map(labels.set_index("date")["label"].astype("float64")).to_numpy(dtype=float)

    ready     = np.isfinite(X).all(axis=1)
    first_day = int(np.argmax(ready))
    if not ready[first_day:].all():
        raise ValueError("inputs have gaps after the warm-up")

    first_retrain = first_day + min_train + horizon
    if first_retrain >= len(dates):
        raise ValueError("not enough history for a first prediction")

    steps = Parallel(n_jobs=n_jobs)(
        delayed(_predict_step)(X, y, first_day, r, min(r + step, len(dates)), horizon)
        for r in range(first_retrain, len(dates), step))
    out = pd.DataFrame([row for rows in steps for row in rows])

    # Dates instead of row numbers, so the file can be checked by eye
    out.insert(0, "date", dates[out.pop("day")].to_numpy())
    out["retrain_date"] = dates[out.pop("retrain_day")].to_numpy()
    out["last_label_end_date"] = dates[out.pop("last_train_day") + horizon].to_numpy()
    return out


if __name__ == "__main__":
    from data.fetch_historical import load_daily

    labels = pd.read_csv(LABELS_CSV, parse_dates=["date", "label_end_date"])
    preds  = walk_forward(load_daily(), labels)
    preds.to_csv(PREDICTIONS_CSV, index=False, float_format="%.4f")

    print(f"\n{preds['retrain_date'].nunique()} models, {len(preds):,} daily predictions "
          f"({preds['date'].iloc[0].date()} → {preds['date'].iloc[-1].date()})")
    print(preds["lookback"].value_counts(normalize=True).sort_index().round(3).to_string())
    print(f"Predictions → {PREDICTIONS_CSV}")
