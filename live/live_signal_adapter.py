"""
live/live_signal_adapter.py  –  Pipeline adapter for live Kite data
====================================================================
Your signal_v2.generate_signals() already accepts optional
df_60m / df_daily arguments with CSV fallback.  This module
just fetches fresh Kite data and passes it in — the Gate0/1/2
logic itself is completely unchanged.

Returns both signals_df AND raw df_60m because ShadowTracker
needs the raw OHLC to recompute trailing SLs (it uses the full
highs/lows arrays indexed from the entry bar forward).
"""

from __future__ import annotations
from typing import Optional
import pandas as pd

from data.kite_data import get_nifty_ohlc_daily, get_nifty_ohlc_60m
from strategy.signal_v2 import generate_signals


def get_full_signals() -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Fetch fresh NIFTY data and run the full Gate0→Gate1→Gate2 pipeline.

    Returns
    -------
    signals_df : generate_signals() output
                 cols: date | open | high | low | close |
                       gate0_state | gate1_bias | signal | path |
                       entry_price | sl_level | risk_pts | risk_pct | atr
    df_60m     : raw 60M OHLC (same bars; used for trailing SL recompute)
    """
    df_60m   = get_nifty_ohlc_60m()
    df_daily = get_nifty_ohlc_daily()
    signals  = generate_signals(df_60m=df_60m, df_daily=df_daily)
    return signals, df_60m