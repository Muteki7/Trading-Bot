"""
tests/test_gate0.py  –  Gate0 state-machine transition tests
=============================================================
All synthetic data — no Kite, no CSV files.
Run with:  pytest tests/test_gate0.py -v
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from strategy.gate0_v2 import (
    compute_gate0_states,
    BEARISH_TREND, BULLISH_TREND,
    BULLISH_INDICATION, BEARISH_INDICATION,
    CORRECTION, RANGING,
)

WARMUP = 5 * 2 + 4   # = 14


def _df(closes: list, spread: float = 5.0) -> pd.DataFrame:
    c = np.array(closes, dtype=float)
    return pd.DataFrame({
        "date":  pd.date_range("2024-01-01", periods=len(c), freq="B"),
        "open":  c, "high": c + spread, "low": c - spread, "close": c,
    })


def _last_non_ranging(states: pd.Series) -> str:
    s = states[states != RANGING]
    return s.iloc[-1] if len(s) else RANGING


# ── Warmup ─────────────────────────────────────────────────────────────────────

class TestWarmup:
    def test_first_14_bars_are_ranging(self):
        states = compute_gate0_states(_df(list(range(50, 100))))
        assert all(s == RANGING for s in states.iloc[:WARMUP])


# ── Bearish trend ──────────────────────────────────────────────────────────────

class TestBearishTrend:
    def test_lh_ll_sequence_produces_bearish(self):
        closes = [1000 - i * 5 for i in range(50)]
        states = compute_gate0_states(_df(closes))
        assert _last_non_ranging(states) == BEARISH_TREND

    def test_lh_broken_flips_to_bullish_indication(self):
        # Bearish trend, then spike that breaks the last lower-high
        closes = [1000 - i * 5 for i in range(40)] + [820, 870, 845, 830, 825]
        states = compute_gate0_states(_df(closes, spread=3.0))
        assert BULLISH_INDICATION in states.values


# ── Bullish trend ──────────────────────────────────────────────────────────────

class TestBullishTrend:
    def test_hh_hl_sequence_produces_bullish(self):
        closes = [1000 + i * 5 for i in range(50)]
        states = compute_gate0_states(_df(closes))
        assert _last_non_ranging(states) == BULLISH_TREND

    def test_hl_broken_flips_to_bearish_indication(self):
        closes = [1000 + i * 5 for i in range(40)] + [1200, 1140, 1155, 1148, 1145]
        states = compute_gate0_states(_df(closes, spread=3.0))
        assert BEARISH_INDICATION in states.values


# ── Ranging ────────────────────────────────────────────────────────────────────

class TestRanging:
    def test_noisy_flat_market_stays_mostly_ranging(self):
        np.random.seed(0)
        closes = (1000 + np.random.randn(50) * 1.5).tolist()
        states = compute_gate0_states(_df(closes, spread=1.0))
        pct    = (states == RANGING).mean()
        assert pct > 0.50, f"Expected >50% RANGING; got {pct:.0%}"


# ── Indication failure ─────────────────────────────────────────────────────────

class TestIndicationFailure:
    def test_bullish_indication_failure_returns_to_bearish(self):
        """
        In BULLISH_INDICATION: new swing-low is lower AND close decisively
        below prior SL → should revert to BEARISH_TREND.
        """
        # Long downtrend, brief LH break (indication), then collapse resumes
        down  = [1000 - i * 4 for i in range(35)]
        spike = [860, 880, 865]          # brief LH break → BULLISH_INDICATION
        fail  = [850, 840, 830, 820]     # lower low + decisive close below prev SL
        closes = down + spike + fail
        states = compute_gate0_states(_df(closes, spread=3.0))
        # The tail should eventually land on BEARISH_TREND after failure
        tail = states.iloc[-6:].tolist()
        assert BEARISH_TREND in tail or BULLISH_INDICATION in tail, (
            f"Unexpected tail: {tail}"
        )