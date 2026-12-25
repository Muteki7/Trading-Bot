"""
signal_v2.py - Master Signal Combiner (v3 - with Reversal Indication layer)
============================================================================
Orchestrates Gate0 -> Gate1 -> Gate2.

Gate0 now produces 6 states:
    BEARISH_TREND, BULLISH_TREND, BEARISH_INDICATION, BULLISH_INDICATION,
    CORRECTION, RANGING

Gate1 maps those to:
    BEARISH, BULLISH             — tradeable (confirmed trend)
    BEARISH_WATCH, BULLISH_WATCH — indication in progress (no trade)
    NO_BIAS                      — neutral / correction / ranging

Gate2 only fires on BEARISH / BULLISH Gate1 bias (unchanged).

ATR is pre-computed on raw 60M bars and passed into Gate2 for the impulse path.
"""
import pandas as pd
import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

# NOTE: data.fetch_historical is intentionally NOT imported at module level.
# In live mode this module is imported by live_signal_adapter which always
# passes df_60m and df_daily directly; fetch_historical does not exist on the
# VPS.  The import only runs in backtest/CLI mode when arguments are omitted.
from strategy.gate0_v2 import compute_gate0_states
from strategy.gate1_v2 import compute_gate1_bias
from strategy.gate2_v2 import compute_gate2_signals, build_daily_consolidation_zones

def _compute_atr14(df: pd.DataFrame) -> np.ndarray:
    """14-period Wilder EWM ATR on 60M OHLC."""
    high       = df["high"]
    low        = df["low"]
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low  - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.ewm(span=14, adjust=False).mean().values


def _map_previous_day(daily_dates, values, trading_dates) -> dict:
    """
    Map each trading date to the value from the last daily bar BEFORE it.

    A day's own bar is only complete after the close, so intraday bars must
    not use it.  Dates with no earlier daily bar are left out of the dict.
    """
    daily_dates = np.asarray(daily_dates)
    values      = np.asarray(values)
    out = {}
    for d in trading_dates:
        pos = np.searchsorted(daily_dates, d, side="left") - 1
        if pos >= 0:
            out[d] = values[pos]
    return out


LOOKBACKS = (2, 4, 8)    # swing lookbacks the SVM can choose from


def generate_signals(df_60m=None, df_daily=None, DEFAULT_LOOKBACK=4):
    """
    Run Gate 0 -> Gate 1 -> Gate 2 and return one row per 60M bar.

    DEFAULT_LOOKBACK is the daily swing lookback:
      - an int: the same lookback every day
      - a Series with one value per row of df_daily: the lookback chosen at
        that day's close.  It takes effect on the next trading day.

    For a Series, the gates run separately for every lookback in LOOKBACKS and
    each bar uses the row of the lookback in force.  The extra columns
    gate0_state_2, gate0_state_4 and gate0_state_8 let an open trade keep the
    lookback it was opened with.
    """
    # ── CSV fallback (backtest / local dev only) ──────────────────────────────
    # fetch_historical does not exist on the VPS.  The import is guarded so
    # live mode (which always passes both DataFrames) never triggers it.
    if df_60m is None or df_daily is None:
        from data.fetch_historical import load_60m, load_daily
        if df_60m is None:
            df_60m = load_60m()
        if df_daily is None:
            df_daily = load_daily()

    if not isinstance(DEFAULT_LOOKBACK, pd.Series):
        return _signals_for_lookback(df_60m, df_daily, int(DEFAULT_LOOKBACK))

    streams = {lb: _signals_for_lookback(df_60m, df_daily, lb) for lb in LOOKBACKS}
    return combine_lookbacks(streams, df_daily["date"], DEFAULT_LOOKBACK)


def combine_lookbacks(streams: dict, daily_dates, lookback) -> pd.DataFrame:
    """
    Pick each 60M bar's row from the stream of the lookback in force.

    streams  : {lookback: generate_signals() output for that fixed lookback}
    lookback : one value per daily date, chosen at that day's close
    """
    chosen = np.asarray(lookback)
    if len(chosen) != len(daily_dates):
        raise ValueError(f"lookback has {len(chosen)} values for {len(daily_dates)} daily bars")
    if not np.isin(chosen, list(streams)).all():
        raise ValueError(f"lookback values must be one of {sorted(streams)}")

    keys   = list(streams)
    n      = len(streams[keys[0]])
    days   = streams[keys[0]]["date"].dt.date
    in_use = _map_previous_day(pd.to_datetime(daily_dates).dt.date, chosen, days.unique())

    # The first day has no earlier daily bar, so its gates are RANGING either way
    bar_lookback = days.map(in_use).fillna(chosen[0]).astype("int64").to_numpy()
    stream_no    = np.array([keys.index(lb) for lb in bar_lookback])

    out = (pd.concat(streams.values(), ignore_index=True)
           .iloc[stream_no * n + np.arange(n)].reset_index(drop=True))
    for lb, stream in streams.items():
        out[f"gate0_state_{lb}"] = stream["gate0_state"].to_numpy()
    return out


def _signals_for_lookback(df_60m, df_daily, lookback: int) -> pd.DataFrame:
    """The full gate pipeline with one lookback for the whole history."""
    df_60m = df_60m.copy()
    df_daily = df_daily.copy()

    df_60m["date"] = pd.to_datetime(df_60m["date"])
    df_daily["date"] = pd.to_datetime(df_daily["date"])

    for col in ["open", "high", "low", "close"]:
        df_60m[col] = pd.to_numeric(df_60m[col], errors="raise")
        df_daily[col] = pd.to_numeric(df_daily[col], errors="raise")

    g0_states = compute_gate0_states(df_daily, DEFAULT_LOOKBACK=lookback)
    df_daily["gate0_state"] = g0_states

    g1_bias = compute_gate1_bias(df_daily, g0_states, DEFAULT_LOOKBACK=lookback)
    df_daily["gate1_bias"] = g1_bias

    daily_zones = build_daily_consolidation_zones(df_daily)
    atr_arr = _compute_atr14(df_60m)

    # Intraday bars see the gates as of the previous completed daily bar.
    daily_dates   = df_daily["date"].dt.date
    trading_dates = df_60m["date"].dt.date.unique()
    date_to_g1 = _map_previous_day(daily_dates, df_daily["gate1_bias"],  trading_dates)
    date_to_g0 = _map_previous_day(daily_dates, df_daily["gate0_state"], trading_dates)

    df_out = compute_gate2_signals(df_60m, g1_bias, date_to_g1, daily_zones, atr_arr=atr_arr)
    df_out["gate0_state"] = df_out["trading_date"].map(date_to_g0).fillna("RANGING")

    for col in ["entry_price", "sl_level"]:
        if col in df_out.columns:
            df_out[col] = pd.to_numeric(df_out[col], errors="coerce")

    # Risk metrics
    df_out["risk_pts"] = np.nan
    df_out["risk_pct"] = np.nan

    for col in ["entry_price", "sl_level"]:
        if col in df_out.columns:
            df_out[col] = pd.to_numeric(df_out[col], errors="coerce")

    short_mask = df_out["signal"] == "SHORT"
    long_mask = df_out["signal"] == "LONG"

    if short_mask.any():
        df_out.loc[short_mask, "risk_pts"] = (
            df_out.loc[short_mask, "sl_level"] - df_out.loc[short_mask, "entry_price"]
        )

    if long_mask.any():
        df_out.loc[long_mask, "risk_pts"] = (
            df_out.loc[long_mask, "entry_price"] - df_out.loc[long_mask, "sl_level"]
        )

    sig_mask = df_out["signal"].isin(["SHORT", "LONG"])
    if sig_mask.any():
        df_out.loc[sig_mask, "risk_pct"] = (
            pd.to_numeric(df_out.loc[sig_mask, "risk_pts"], errors="coerce") /
            pd.to_numeric(df_out.loc[sig_mask, "entry_price"], errors="coerce") * 100
        ).round(3)

    df_out["risk_pts"] = pd.to_numeric(df_out["risk_pts"], errors="coerce")
    df_out["risk_pct"] = pd.to_numeric(df_out["risk_pct"], errors="coerce")
    df_out["atr"] = pd.Series(np.round(atr_arr, 2), index=df_out.index, dtype="float64")

    df_out["lookback"] = lookback

    cols = [
        "date", "open", "high", "low", "close", "lookback",
        "gate0_state", "gate1_bias", "signal", "path",
        "entry_price", "sl_level", "risk_pts", "risk_pct", "atr"
    ]
    return df_out[cols].reset_index(drop=True)



if __name__ == "__main__":
    signals = generate_signals()
    short_sigs = signals[signals["signal"] == "SHORT"]
    long_sigs  = signals[signals["signal"] == "LONG"]
    total = len(signals)

    print(f"\n{'='*60}")
    print(f"  SIGNAL SUMMARY ({signals['date'].min().date()} -> {signals['date'].max().date()})")
    print(f"{'='*60}")
    print(f"  Total 60M bars  : {total:,}")
    for path in ["TRENDING", "BREAKOUT", "IMPULSE"]:
        s_cnt = (short_sigs["path"] == path).sum()
        l_cnt = (long_sigs["path"]  == path).sum()
        print(f"  {path:<10} SHORT: {s_cnt:>4}   LONG: {l_cnt:>4}   total: {s_cnt+l_cnt:>4}")
    print(f"\nGate 0 distribution:")
    print(signals.drop_duplicates("date", keep="last")["gate0_state"].value_counts().to_string())
    print(f"\nGate 1 distribution:")
    print(signals.drop_duplicates("date", keep="last")["gate1_bias"].value_counts().to_string())
