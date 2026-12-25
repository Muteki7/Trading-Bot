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

# ── at top of signal_v2.py, after existing imports ───────────────────
from pathlib import Path as _Path
_SVM_MODEL = _Path(__file__).parent / "svm_lookback.pkl"
_svm_available = _SVM_MODEL.exists()

if _svm_available:
    from strategy.svm_predictor import predict_lookback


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


def generate_signals(df_60m=None, df_daily=None, DEFAULT_LOOKBACK = 4):
    # ── CSV fallback (backtest / local dev only) ──────────────────────────────
    # fetch_historical does not exist on the VPS.  The import is guarded so
    # live mode (which always passes both DataFrames) never triggers it.
    if df_60m is None or df_daily is None:
        from data.fetch_historical import load_60m, load_daily
        if df_60m is None:
            df_60m = load_60m()
        if df_daily is None:
            df_daily = load_daily()

    df_60m = df_60m.copy()
    df_daily = df_daily.copy()

    df_60m["date"] = pd.to_datetime(df_60m["date"])
    df_daily["date"] = pd.to_datetime(df_daily["date"])

    # ── SVM dynamic lookback injection (VPS only) ─────────────────────
    if _svm_available and not isinstance(DEFAULT_LOOKBACK, pd.Series):
        try:
            preddf = predict_lookback(df_daily)
            preddf["date"] = pd.to_datetime(preddf["date"]).dt.normalize()
            _daily_work = df_daily.copy()
            _daily_work["date"] = pd.to_datetime(_daily_work["date"]).dt.normalize()
            _daily_work = _daily_work.merge(
                preddf[["date", "predictedlookback"]], on="date", how="left"
            )
            _daily_work["predictedlookback"] = (
                _daily_work["predictedlookback"]
                .ffill()
                .fillna(DEFAULT_LOOKBACK)
                .astype(int)
            )
            DEFAULT_LOOKBACK = _daily_work["predictedlookback"]
            df_daily = _daily_work
        except Exception as exc:
            import logging
            logging.getLogger(__name__).warning(
                f"SVM predict_lookback failed, falling back to LB={DEFAULT_LOOKBACK}: {exc}"
            )

    for col in ["open", "high", "low", "close"]:
        df_60m[col] = pd.to_numeric(df_60m[col], errors="raise")
        df_daily[col] = pd.to_numeric(df_daily[col], errors="raise")

    g0_states = compute_gate0_states(df_daily, DEFAULT_LOOKBACK=DEFAULT_LOOKBACK)
    df_daily["gate0_state"] = g0_states

    g1_bias = compute_gate1_bias(df_daily, g0_states, DEFAULT_LOOKBACK=DEFAULT_LOOKBACK)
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

    cols = [
        "date", "open", "high", "low", "close",
        "gate0_state", "gate1_bias", "signal", "path",
        "entry_price", "sl_level", "risk_pts", "risk_pct", "atr"
    ]
    return df_out[cols].reset_index(drop=True)



# To deal with the lookback naming inconsistency
def _normalize_pred_columns(preddf: pd.DataFrame) -> pd.DataFrame:
    pred = preddf.copy()

    rename_map = {}
    if "predicted_lookback" in pred.columns:
        rename_map["predicted_lookback"] = "predictedlookback"
    if "predictedlookbacklabel" in pred.columns:
        # if this column contains numeric lookbacks in your current workflow,
        # normalize it to predictedlookback for internal use
        rename_map["predictedlookbacklabel"] = "predictedlookback"

    if rename_map:
        pred = pred.rename(columns=rename_map)

    if "predictedlookback" not in pred.columns:
        raise KeyError(
            "preddf must contain one of: predictedlookback, predictedlookbacklabel, predicted_lookback"
        )

    pred["predictedlookback"] = pd.to_numeric(pred["predictedlookback"], errors="raise").astype("int64")
    return pred

def generate_svm_test_signals(df_60m, df_daily, preddf, fallback_lookback=4, history=4):
    pred = _normalize_pred_columns(preddf)
    pred["date"] = pd.to_datetime(pred["date"]).dt.normalize()

    pred = (
        pred[["date", "predictedlookback"]]
        .drop_duplicates("date", keep="last")
        .sort_values("date")
        .reset_index(drop=True)
    )

    daily = df_daily.copy()
    daily["date"] = pd.to_datetime(daily["date"]).dt.normalize()
    for col in ["open", "high", "low", "close"]:
        daily[col] = pd.to_numeric(daily[col], errors="raise")
    daily = daily.sort_values("date").reset_index(drop=True)

    intraday = df_60m.copy()
    intraday["date"] = pd.to_datetime(intraday["date"])
    for col in ["open", "high", "low", "close"]:
        intraday[col] = pd.to_numeric(intraday[col], errors="raise")
    intraday = intraday.sort_values("date").reset_index(drop=True)

    test_start = pred["date"].min()
    test_end = pred["date"].max()
    max_lb = int(pred["predictedlookback"].max())
    warmup_bars = max_lb * 2 + history + 5

    start_idx = daily.index[daily["date"] >= test_start][0]
    end_idx = daily.index[daily["date"] <= test_end][-1]
    daily_start_idx = max(0, start_idx - warmup_bars)

    daily_bt = daily.iloc[daily_start_idx:end_idx + 1].copy()
    daily_bt = daily_bt.merge(pred, on="date", how="left")

    daily_bt["predictedlookback"] = (
        daily_bt["predictedlookback"]
        .ffill()
        .fillna(fallback_lookback)
        .astype("int64")
    )

    intraday_bt = intraday[
        (intraday["date"].dt.normalize() >= test_start) &
        (intraday["date"].dt.normalize() <= test_end)
    ].copy()

    signals = generate_signals(
        df_60m=intraday_bt,
        df_daily=daily_bt,
        DEFAULT_LOOKBACK=daily_bt["predictedlookback"]
    )

    signals["date"] = pd.to_datetime(signals["date"])
    signals["trading_day"] = signals["date"].dt.normalize()

    signals = signals.merge(
        pred.rename(columns={"date": "trading_day"}),
        on="trading_day",
        how="left"
    )

    signals["predictedlookback"] = pd.to_numeric(signals["predictedlookback"], errors="coerce")

    return signals[
        (signals["trading_day"] >= test_start) &
        (signals["trading_day"] <= test_end)
    ].reset_index(drop=True)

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
