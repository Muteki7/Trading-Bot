"""
compare.py  -  Does the SVM lookback help?
==========================================
Every row starts on the first day the SVM can trade, with the same capital,
slippage and costs:

  - the SVM's walk-forward lookback
  - fixed lookbacks 2, 4 and 8
  - 200 copies of the SVM's own choices, shifted in time.  They switch just as
    often, but at the wrong moments, so they show what luck looks like.
  - buy and hold NIFTY 50 (no leverage, no costs, no dividends)

Run:     python svm/compare.py      (after walk_forward.py)
Writes:  results/svm_comparison.csv, svm_by_year.csv, svm_shifted.csv, svm_comparison.png
"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import run_backtest_v3 as bt
from strategy.signal_v2 import LOOKBACKS, combine_lookbacks, generate_signals
from svm.make_labels import LABELS_CSV, WORKERS
from svm.walk_forward import PREDICTIONS_CSV, balanced_accuracy

RESULTS   = ROOT / "results"
N_SHIFTS  = 200
METRICS   = {"cagr_pct": "annual_return_pct", "max_drawdown_pct": "max_drawdown_pct",
             "sharpe_ratio": "sharpe", "profit_factor": "profit_factor", "total_trades": "trades"}


def curve_stats(curve: pd.Series, start_value: float) -> dict:
    """The backtest's own metrics for a plain value curve."""
    values  = np.r_[start_value, curve.to_numpy(dtype=float)]
    returns = values[1:] / values[:-1] - 1
    years   = (curve.index[-1] - curve.index[0]).days / 365.25
    return {
        "annual_return_pct": ((values[-1] / values[0]) ** (1 / years) - 1) * 100,
        "max_drawdown_pct":  (1 - values / np.maximum.accumulate(values)).max() * 100,
        "sharpe":            returns.mean() / returns.std(ddof=1) * np.sqrt(bt.TRADING_DAYS_PER_YEAR),
    }


def yearly_returns(curve: pd.Series, start_value: float) -> pd.Series:
    ends = curve.groupby(curve.index.year).last()
    return (ends / ends.shift(1, fill_value=start_value) - 1) * 100


def run(signals):
    trades, summary, _ = bt.run_backtest(signals.reset_index(drop=True))
    return trades, {new: summary[old] for old, new in METRICS.items()}


# ── Shifted copies (run in worker processes) ───────────────────────────────────
_shared = {}


def _init(streams, dates, lookback, in_window, predicted):
    _shared.update(streams=streams, dates=dates, lookback=lookback,
                   in_window=in_window, predicted=predicted)


def _run_shift(shift):
    s = _shared
    shifted = s["lookback"].copy()
    shifted[s["predicted"]] = np.roll(shifted[s["predicted"]], shift)
    signals = combine_lookbacks(s["streams"], s["dates"], shifted)
    return {"shift_days": int(shift), **run(signals[s["in_window"]])[1]}


def main():
    from data.fetch_historical import load_60m, load_daily

    df_60m, df_daily = load_60m(), load_daily()
    lookback, first  = bt.load_svm_lookbacks(df_daily)
    lookback  = lookback.to_numpy()
    streams   = {lb: generate_signals(df_60m, df_daily, DEFAULT_LOOKBACK=lb) for lb in LOOKBACKS}
    in_window = (streams[LOOKBACKS[0]]["date"].dt.normalize() > first).to_numpy()
    days      = pd.to_datetime(df_daily["date"]).dt.normalize()
    predicted = (days >= first).to_numpy()

    rows, curves = {}, {}
    signals = {"SVM lookback": combine_lookbacks(streams, days, lookback)[in_window]}
    signals.update({f"Fixed {lb}": streams[lb][in_window] for lb in LOOKBACKS})
    for name, sig in signals.items():
        trades, rows[name] = run(sig)
        curves[name] = bt.daily_equity_curve(sig.reset_index(drop=True), trades)
        if name == "SVM lookback":
            svm_trades = trades

    # Buy at the first open the strategy could trade, hold to the last close
    window     = signals["SVM lookback"]
    closes     = window.groupby(window["date"].dt.normalize())["close"].last()
    first_open = float(window["open"].iloc[0])
    rows["Buy and hold NIFTY 50"]   = curve_stats(closes, first_open)
    curves["Buy and hold NIFTY 50"] = closes / first_open * bt.INITIAL_EQUITY

    # At least 20 days away from the real timing, spread over the whole window
    shifts = np.unique(np.linspace(20, predicted.sum() - 20, N_SHIFTS).astype(int))
    with ProcessPoolExecutor(WORKERS, initializer=_init,
                             initargs=(streams, days, lookback, in_window, predicted)) as pool:
        shifted = pd.DataFrame(pool.map(_run_shift, shifts, chunksize=4))
    metrics = list(METRICS.values())
    rows["Time-shifted SVM (median of 200)"] = shifted[metrics].median().to_dict()

    table = pd.DataFrame(rows).T[metrics].astype(float).round(2)
    years = pd.DataFrame({n: yearly_returns(c, bt.INITIAL_EQUITY) for n, c in curves.items()}).round(1)
    years.index.name = "year"
    RESULTS.mkdir(exist_ok=True)
    table.to_csv(RESULTS / "svm_comparison.csv", index_label="run")
    years.to_csv(RESULTS / "svm_by_year.csv")
    shifted.to_csv(RESULTS / "svm_shifted.csv", index=False)

    # ── How good are the predictions themselves? ──────────────────────────────
    preds  = pd.read_csv(PREDICTIONS_CSV, parse_dates=["date"])
    scored = preds.merge(pd.read_csv(LABELS_CSV, parse_dates=["date"])[["date", "label"]],
                         on="date").dropna(subset="label")
    changed  = np.diff(lookback[predicted]) != 0
    switch_days = days[predicted].to_numpy()[1:][changed]
    crossed  = sum(((switch_days >= np.datetime64(t.entry_date.normalize()))
                    & (switch_days < np.datetime64(t.exit_date.normalize()))).any()
                   for t in svm_trades.itertuples())
    real = rows["SVM lookback"]

    print(f"\nTrading from {window['date'].iloc[0].date()} to {window['date'].iloc[-1].date()}\n")
    print(table.to_string())
    print(f"\nCalendar-year return, %:\n{years.to_string()}")
    print("\nSVM lookback against its time-shifted copies:")
    for m in ("annual_return_pct", "sharpe"):
        print(f"  beats {(shifted[m] < real[m]).mean():.0%} on {m}")
    print(f"\nBalanced accuracy {balanced_accuracy(scored['label'], scored['lookback']):.3f} "
          f"on {len(scored):,} labelled days (chance is 0.333)")
    print("Share of days per lookback:", preds["lookback"].value_counts(normalize=True)
          .sort_index().round(2).to_dict())
    print(f"Switches: {changed.sum()}. Trades with a switch while open: {crossed} of {len(svm_trades)}")

    # ── Chart ─────────────────────────────────────────────────────────────────
    style = {"SVM lookback": ("#1D9E75", 2.2), "Fixed 2": ("#EF9F27", 1.1), "Fixed 4": ("#378ADD", 1.1),
             "Fixed 8": ("#9B59B6", 1.1), "Buy and hold NIFTY 50": ("#555555", 1.6)}
    fig, ax = plt.subplots(figsize=(12, 6))
    for name, curve in curves.items():
        ax.plot(curve.index, curve / 1000, label=name, color=style[name][0], linewidth=style[name][1])
    ax.axhline(bt.INITIAL_EQUITY / 1000, color="#bbbbbb", linewidth=0.8)
    ax.set_ylabel("Account value (₹ thousand)")
    ax.set_title("SVM lookback, fixed lookbacks and buy and hold, after costs")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(RESULTS / "svm_comparison.png", dpi=150)
    print(f"\nResults → {RESULTS}")


if __name__ == "__main__":
    main()
