"""
data/kite_data.py  –  KiteConnect OHLC loader for NIFTY 50
===========================================================
Gate0 + Gate1 run on DAILY bars.  Gate2 runs on 60M bars.
Both are fetched here with lookbacks calculated from the
actual warmup requirements of each gate:

  Gate0 warmup = lookback*2 + history = 5*2+4 = 14 trading days
  Gate1 needs  2+ confirmed swing points after warmup
  → 90 calendar days ≈ 63 trading days is a safe daily buffer.

  Gate2 SWING_LOOKBACK=3 each side → 6 bars per swing point
  ATR14 warmup = 14 bars
  Donchian impulse filter = 14 bars
  → 60 calendar days ≈ 480 60M bars (8 bars/trading day on NSE)
    is well above all Gate2 requirements.

Auth: read from environment variables, never hardcoded.
  export KITE_API_KEY="..."
  export KITE_ACCESS_TOKEN="..."

NIFTY_TOKEN = 256265  (NSE:NIFTY 50 index — this is constant)
"""

from __future__ import annotations
import os
import pandas as pd
from datetime import datetime, timedelta
from kiteconnect import KiteConnect

NIFTY_TOKEN: int = 256265   # NSE NIFTY 50 index instrument token

DAILY_LOOKBACK_DAYS: int   = 250  # calendar days for daily data
SIXTY_MIN_LOOKBACK_DAYS: int = 120 # calendar days for 60M data

_kite: KiteConnect | None = None


def _get_kite() -> KiteConnect:
    global _kite
    if _kite is None:
        _kite = KiteConnect(api_key=os.environ["KITE_API_KEY"])
        _kite.set_access_token(os.environ["KITE_ACCESS_TOKEN"])
    return _kite


def _fetch(interval: str, lookback_days: int) -> pd.DataFrame:
    """
    Internal helper.  Returns DataFrame with columns:
        date | open | high | low | close | volume
    where 'date' is tz-naive to match the CSV schema used by the
    existing fetch_historical.py loaders (Gate0 compares date.date()
    keys, so timezone mismatches would silently produce NO_BIAS).
    """
    kite    = _get_kite()
    to_dt   = datetime.now()
    from_dt = to_dt - timedelta(days=lookback_days)

    raw = kite.historical_data(
        instrument_token = NIFTY_TOKEN,
        from_date        = from_dt,
        to_date          = to_dt,
        interval         = interval,
        continuous       = False,
        oi               = False,
    )

    df = pd.DataFrame(raw)
    # KiteConnect returns Asia/Calcutta timezone-aware timestamps.
    # Strip tzinfo so date comparisons with .dt.date work identically
    # to the CSV-based flow used in backtesting.
    df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None)
    df = df.sort_values("date").reset_index(drop=True)
    return df[["date", "open", "high", "low", "close", "volume"]]


def get_nifty_ohlc_daily(lookback_days: int = DAILY_LOOKBACK_DAYS) -> pd.DataFrame:
    return _fetch("day", lookback_days)


def get_nifty_ohlc_60m(lookback_days: int = SIXTY_MIN_LOOKBACK_DAYS) -> pd.DataFrame:
    return _fetch("60minute", lookback_days)