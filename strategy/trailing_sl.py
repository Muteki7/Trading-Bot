"""
strategy/trailing_sl.py  –  Trailing SL helpers (shared)
=========================================================
Single source of truth for trailing stop logic.
Imported by:  run_backtest_v3.py  AND  live/shadow_tracker.py

Both functions take absolute indices into the full arrays and
slice [entry_bar : i] internally.  Bar i itself is left out: the stop
being tested against bar i must come from bars that closed before it.

SL movement rules:
  SHORT → SL can only move DOWN  (latest swing HIGH inside window)
  LONG  → SL can only move UP    (latest swing LOW  inside window)

New version logic:
strategy/trailing_sl.py  –  Trailing SL helpers (shared)

New version: trail to last LH/HL only after a fresh LL/HH has formed
on 60M structure.  Entries are unchanged (Gate2 still uses SWING_LOOKBACK).

"""

from __future__ import annotations
import numpy as np
from strategy.gate2_v2 import _swing_highs_idx, _swing_lows_idx, SWING_LOOKBACK

TRAIL_SWING_LOOKBACK = 2 #Keeping lookback tight to see how it performs.

def _latest_confirmed_short_LH(window_highs: np.ndarray,
                               window_lows: np.ndarray) -> float | None:
    """
    Find the LH that precedes the latest confirmed LL inside the window.

    Pattern (relative indices in the window):
        SL_prev  <  SH_last  <  SL_last
        low[SL_last] < low[SL_prev]
    """
    sh_idx = _swing_highs_idx(window_highs, TRAIL_SWING_LOOKBACK)
    sl_idx = _swing_lows_idx(window_lows,  TRAIL_SWING_LOOKBACK)

    if len(sl_idx) < 2 or len(sh_idx) < 1:
        return None

    ll_idx      = sl_idx[-1]
    prev_ll_idx = sl_idx[-2]
    lh_idx      = sh_idx[-1]

    # Ensure ordering: LL_prev → LH → LL
    if not (prev_ll_idx < lh_idx < ll_idx):
        return None

    # Ensure the newest SL is actually a *lower* low (trend extension)
    if window_lows[ll_idx] >= window_lows[prev_ll_idx]:
        return None

    # LH price to trail against
    return window_highs[lh_idx]


def update_trailing_sl_short(
    highs: np.ndarray,
    lows: np.ndarray,
    i: int,
    entry_bar: int,
    current_sl: float,
) -> float:
    """
    Stop in force DURING bar i, built from bars that closed before it.
    SHORT: SL can only move DOWN.
    Move SL to the last LH *only after* a new LL has been printed on 60M.
    """
    if i <= entry_bar:
        return current_sl

    window_highs = highs[entry_bar : i]
    window_lows  = lows[entry_bar : i]

    lh_price = _latest_confirmed_short_LH(window_highs, window_lows)
    if lh_price is None:
        return current_sl

    # Only ever tighten (move closer to price)
    return min(lh_price, current_sl)


def _latest_confirmed_long_HL(window_highs: np.ndarray,
                              window_lows: np.ndarray) -> float | None:
    """
    Find the HL that precedes the latest confirmed HH inside the window.

    Pattern:
        SH_prev  <  SL_last  <  SH_last
        high[SH_last] > high[SH_prev]
    """
    sh_idx = _swing_highs_idx(window_highs, TRAIL_SWING_LOOKBACK)
    sl_idx = _swing_lows_idx(window_lows,  TRAIL_SWING_LOOKBACK)

    if len(sh_idx) < 2 or len(sl_idx) < 1:
        return None

    hh_idx      = sh_idx[-1]
    prev_hh_idx = sh_idx[-2]
    hl_idx      = sl_idx[-1]

    # Ensure ordering: HH_prev → HL → HH
    if not (prev_hh_idx < hl_idx < hh_idx):
        return None

    # Ensure the newest SH is actually a *higher* high
    if window_highs[hh_idx] <= window_highs[prev_hh_idx]:
        return None

    return window_lows[hl_idx]


def update_trailing_sl_long(
    highs: np.ndarray,
    lows: np.ndarray,
    i: int,
    entry_bar: int,
    current_sl: float,
) -> float:
    """
    Stop in force DURING bar i, built from bars that closed before it.
    LONG: SL can only move UP.
    Move SL to the last HL *only after* a new HH has been printed on 60M.
    """
    if i <= entry_bar:
        return current_sl

    window_highs = highs[entry_bar : i]
    window_lows  = lows[entry_bar : i]

    hl_price = _latest_confirmed_long_HL(window_highs, window_lows)
    if hl_price is None:
        return current_sl

    # Only ever tighten
    return max(hl_price, current_sl)