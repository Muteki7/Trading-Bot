"""
make_labels.py  -  Which lookback worked best over the next 120 trading days?
=============================================================================
For every day t, backtests trading days t+1 to t+120 with lookback 2, 4 and 8
and labels the day with the best one.  The label therefore depends on prices up
to label_end_date, and training must not use it before that date.

Run:     python svm/make_labels.py
Writes:  data/svm/labels.csv
"""
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import run_backtest_v3 as bt
from strategy.signal_v2 import LOOKBACKS, generate_signals

LABELS_CSV  = ROOT / "data" / "svm" / "labels.csv"
HORIZON     = 120     # trading days each label looks ahead
MIN_MARGIN  = 0.05    # the best score must beat the runner-up by 5 %
DD_LIMIT    = 15.0    # drawdown (%) above which the score is cut
WORKERS     = max(1, min(12, (os.cpu_count() or 2) // 2))


def score(trades: pd.DataFrame, max_dd_pct: float) -> float:
    """
    Average points per trade after costs, scaled by how steady the equity curve
    is and by drawdown.  This is the notebook's formula; NaN means no trades.
    """
    if len(trades) == 0:
        return np.nan
    points  = trades["pnl_rupees"] / (bt.LOT_SIZE * trades["lots"])
    average = float(points.mean())
    if average <= 0:
        return average * 2.0

    equity, r2 = trades["equity_after"].to_numpy(dtype=float), 0.0
    if len(equity) >= 3:
        x      = np.arange(len(equity))
        resid  = equity - np.polyval(np.polyfit(x, equity, 1), x)
        ss_tot = ((equity - equity.mean()) ** 2).sum()
        r2     = max(0.0, 1.0 - (resid ** 2).sum() / ss_tot) if ss_tot > 1e-10 else 0.0

    if max_dd_pct <= DD_LIMIT:
        penalty = 1.0 - 0.10 * max_dd_pct / DD_LIMIT
    elif max_dd_pct <= 2 * DD_LIMIT:
        penalty = max(0.15, 1.0 - (max_dd_pct - DD_LIMIT) / DD_LIMIT)
    else:
        penalty = 0.05
    return average * (0.4 + 0.6 * r2) * penalty


def pick(scores: dict):
    """The best lookback, or None if none made money or the top two are too close."""
    ranked = sorted(((s, lb) for lb, s in scores.items() if s > 0), reverse=True)
    if not ranked:
        return None
    if len(ranked) > 1 and (ranked[0][0] - ranked[1][0]) / ranked[0][0] < MIN_MARGIN:
        return None
    return ranked[0][1]


# ── One label (runs in worker processes) ───────────────────────────────────────
_shared = {}


def _init(streams, bar_days):
    _shared.update(streams=streams, bar_days=bar_days)


def _score_window(window):
    start, end = window
    in_window  = (_shared["bar_days"] >= start) & (_shared["bar_days"] <= end)
    out = {}
    for lb, stream in _shared["streams"].items():
        trades, summary, _ = bt.run_backtest(stream[in_window])
        out[lb] = score(trades, summary.get("max_drawdown_pct", 0.0))
    return out


def make_labels(df_60m, df_daily, horizon=HORIZON, first_day=0, workers=WORKERS) -> pd.DataFrame:
    """One row per day whose full horizon is in the data. No label = NaN."""
    streams  = {lb: generate_signals(df_60m, df_daily, DEFAULT_LOOKBACK=lb) for lb in LOOKBACKS}
    bar_days = streams[LOOKBACKS[0]]["date"].dt.normalize().to_numpy()
    days     = pd.to_datetime(df_daily["date"]).dt.normalize().to_numpy()

    rows    = range(first_day, len(days) - horizon)
    windows = [(days[t + 1], days[t + horizon]) for t in rows]
    if workers > 1:
        with ProcessPoolExecutor(workers, initializer=_init, initargs=(streams, bar_days)) as pool:
            scores = list(pool.map(_score_window, windows, chunksize=16))
    else:
        _init(streams, bar_days)
        scores = [_score_window(w) for w in windows]

    out = pd.DataFrame({
        "date":           days[list(rows)],
        "label_end_date": [w[1] for w in windows],
        "label":          pd.array([pick(s) for s in scores], dtype="Int64"),
    })
    for lb in LOOKBACKS:
        out[f"score_{lb}"] = [s[lb] for s in scores]
    return out


if __name__ == "__main__":
    from data.fetch_historical import load_60m, load_daily

    labels = make_labels(load_60m(), load_daily())
    LABELS_CSV.parent.mkdir(parents=True, exist_ok=True)
    labels.to_csv(LABELS_CSV, index=False, float_format="%.4f")

    print(f"\n{len(labels):,} days, {labels['label'].notna().sum():,} with a clear best lookback")
    print(labels["label"].value_counts(dropna=False).sort_index().to_string())
    print(f"Labels → {LABELS_CSV}")
