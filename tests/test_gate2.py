"""
tests/test_gate2.py  –  Gate2 entry-trigger tests
===================================================
Tests Path A (TRENDING) and Path C (IMPULSE) using synthetic data.
Run with:  pytest tests/test_gate2.py -v
"""

import sys
from pathlib import Path
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from strategy.gate2_v2 import (
    _check_trending_short, _check_trending_long,
    _check_impulse_short,  _check_impulse_long,
    _swing_highs_idx, _swing_lows_idx, SWING_LOOKBACK,
)


def _arrays(closes, spread=5.0):
    c = np.array(closes, dtype=float)
    return c + spread, c - spread, c   # highs, lows, closes


# ── Swing helpers ──────────────────────────────────────────────────────────────

class TestSwingHelpers:
    def test_high_at_peak(self):
        h = np.array([1, 2, 5, 3, 2, 4, 2, 1], dtype=float)
        assert 2 in _swing_highs_idx(h, 1)

    def test_low_at_trough(self):
        l = np.array([5, 3, 1, 4, 3, 2, 4, 5], dtype=float)
        idx = _swing_lows_idx(l, 1)
        assert 2 in idx or 5 in idx

    def test_no_duplicate_indices(self):
        h = np.array([1, 3, 2, 5, 3, 4, 2, 3], dtype=float)
        idx = _swing_highs_idx(h, 1)
        assert len(idx) == len(set(idx))


# ── TRENDING SHORT ─────────────────────────────────────────────────────────────

class TestTrendingShort:
    def test_fires_on_ll_lh_breakdown(self):
        """
        Structure: SL1=100, LH=108, SL2=90 (LL < SL1), then close breaks below SL2.
        TRENDING SHORT should fire.
        """
        closes = [
            103, 108, 100, 96, 100,   # SL1 ~ 96, SH ~ 108
            105, 100, 95,  90, 93,    # SL2 = 90 (LL), LH = 105
            93,  91,  88,             # close breaks below SL2
        ]
        highs, lows, closes_arr = _arrays(closes, spread=2.0)
        sh = _swing_highs_idx(highs, SWING_LOOKBACK)
        sl = _swing_lows_idx(lows,  SWING_LOOKBACK)

        found = None
        for i in range(len(closes_arr) - 5, len(closes_arr)):
            r = _check_trending_short(highs, lows, closes_arr, i, sh, sl)
            if r is not None:
                found = r
                break

        assert found is not None, "TRENDING SHORT should have fired"
        assert found["signal"] == "SHORT"
        assert found["path"]   == "TRENDING"

    def test_no_signal_with_ascending_lows(self):
        """No LL condition → no signal."""
        closes = [90, 95, 92, 97, 95, 100, 98, 103]
        highs, lows, closes_arr = _arrays(closes, spread=2.0)
        sh = _swing_highs_idx(highs, SWING_LOOKBACK)
        sl = _swing_lows_idx(lows,  SWING_LOOKBACK)
        for i in range(len(closes_arr)):
            assert _check_trending_short(highs, lows, closes_arr, i, sh, sl) is None


# ── TRENDING LONG ──────────────────────────────────────────────────────────────

class TestTrendingLong:
    def test_fires_on_hh_hl_breakout(self):
        """
        Structure: SH1=105, HL=100, SH2=112 (HH > SH1), then close breaks above SH2.
        TRENDING LONG should fire.
        """
        closes = [
            100, 105, 100, 97, 100,   # SH1 ~ 105
            108, 105, 100, 103, 112,  # SH2 = 112 (HH), HL ~ 100
            111, 108, 113,            # close breaks above SH2
        ]
        highs, lows, closes_arr = _arrays(closes, spread=2.0)
        sh = _swing_highs_idx(highs, SWING_LOOKBACK)
        sl = _swing_lows_idx(lows,  SWING_LOOKBACK)

        found = None
        for i in range(len(closes_arr) - 5, len(closes_arr)):
            r = _check_trending_long(highs, lows, closes_arr, i, sh, sl)
            if r is not None:
                found = r
                break

        assert found is not None, "TRENDING LONG should have fired"
        assert found["signal"] == "LONG"
        assert found["path"]   == "TRENDING"


# ── IMPULSE SHORT ──────────────────────────────────────────────────────────────

class TestImpulseShort:
    def test_fires_on_large_bearish_donchian_break(self):
        """
        Checks A–D all pass:
          A. Large bar (TR >> ATR)
          B. Close in bottom 25% of bar
          C. Low breaks 14-bar Donchian low
          D. Enough prior bars closed above the band
        """
        n = 25
        closes = np.linspace(1000, 995, n).copy()
        highs  = closes + 4.0
        lows   = closes - 4.0

        # Final bar: massive bearish break
        closes[-1] = 965.0
        lows[-1]   = 960.0   # breaks all prior lows (Donchian break)
        highs[-1]  = 990.0   # large range

        atr = np.full(n, 4.5)   # real ATR ≈ 8; make it small so TR > 1.8*ATR

        result = _check_impulse_short(highs, lows, closes, atr, n - 1)
        assert result is not None,          "IMPULSE SHORT should have fired"
        assert result["signal"]      == "SHORT"
        assert result["path"]        == "IMPULSE"
        assert result["entry_price"] == closes[-1]
        assert result["sl_level"]    == highs[-1]

    def test_no_signal_if_bar_too_small(self):
        n = 20
        closes = np.ones(n) * 1000.0
        highs  = closes + 3.0
        lows   = closes - 3.0
        lows[-1]   = 985.0   # breaks structure
        closes[-1] = 986.0
        atr = np.full(n, 50.0)   # huge ATR → bar too small
        assert _check_impulse_short(highs, lows, closes, atr, n - 1) is None


# ── IMPULSE LONG ───────────────────────────────────────────────────────────────

class TestImpulseLong:
    def test_fires_on_large_bullish_donchian_break(self):
        n = 25
        closes = np.linspace(990, 996, n).copy()
        highs  = closes + 4.0
        lows   = closes - 4.0

        closes[-1] = 1030.0
        highs[-1]  = 1035.0   # breaks all prior highs
        lows[-1]   = 1005.0

        atr = np.full(n, 4.5)

        result = _check_impulse_long(highs, lows, closes, atr, n - 1)
        assert result is not None,          "IMPULSE LONG should have fired"
        assert result["signal"]      == "LONG"
        assert result["path"]        == "IMPULSE"
        assert result["sl_level"]    == lows[-1]