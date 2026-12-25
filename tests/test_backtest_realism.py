"""
tests/test_backtest_realism.py  –  No-lookahead, fill, cost and metric tests
============================================================================
All synthetic data — no Kite, no CSV files.
Run with:  python -m pytest tests/test_backtest_realism.py -v
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

import run_backtest_v3 as bt
import strategy.signal_v2 as signal_v2
from strategy.gate0_v2 import compute_gate0_states
from strategy.gate1_v2 import compute_gate1_bias
from strategy.trailing_sl import update_trailing_sl_long, update_trailing_sl_short

BARS_PER_DAY = 7


def _market(n_days=220, seed=3):
    """Random-walk 60M bars, plus the daily bars built from them."""
    rng   = np.random.default_rng(seed)
    n     = n_days * BARS_PER_DAY
    close = 10_000 * np.exp(np.cumsum(rng.normal(0, 0.004, n)))
    open_ = np.r_[10_000, close[:-1]] * (1 + rng.normal(0, 0.0005, n))
    high  = np.maximum(open_, close) * (1 + rng.uniform(0, 0.002, n))
    low   = np.minimum(open_, close) * (1 - rng.uniform(0, 0.002, n))
    days  = pd.date_range("2024-01-01", periods=n_days, freq="B")
    dates = [d + pd.Timedelta(hours=9 + h, minutes=15) for d in days for h in range(BARS_PER_DAY)]
    df_60m = pd.DataFrame({"date": dates, "open": open_, "high": high, "low": low, "close": close})
    return df_60m, _to_daily(df_60m)


def _to_daily(df_60m):
    g = df_60m.groupby(df_60m["date"].dt.normalize())
    return g.agg(open=("open", "first"), high=("high", "max"),
                 low=("low", "min"), close=("close", "last")).reset_index()


# ── Lookahead ──────────────────────────────────────────────────────────────────

class TestNoLookahead:
    """Cutting off the future must never change a value already produced."""

    @pytest.mark.parametrize("varying_lookback", [False, True])
    def test_daily_gates(self, varying_lookback):
        _, daily = _market()
        lb = (pd.Series(np.random.default_rng(0).choice([2, 4, 8], len(daily)))
              if varying_lookback else 4)

        def gates(n):
            d = daily.iloc[:n]
            look = lb.iloc[:n] if varying_lookback else lb
            g0 = compute_gate0_states(d, DEFAULT_LOOKBACK=look)
            return g0, compute_gate1_bias(d, g0, DEFAULT_LOOKBACK=look)

        full0, full1 = gates(len(daily))
        assert full0.nunique() > 2    # the data really exercises the state machine
        for n in range(60, len(daily)):
            cut0, cut1 = gates(n)
            assert cut0.iloc[-1] == full0.iloc[n - 1]
            assert cut1.iloc[-1] == full1.iloc[n - 1]

    def test_full_pipeline(self, monkeypatch):
        monkeypatch.setattr(signal_v2, "_svm_available", False)
        df_60m, daily = _market()
        full = signal_v2.generate_signals(df_60m, daily)
        assert set(full["signal"]) == {"NONE", "LONG", "SHORT"}

        cuts = set(range(400, len(df_60m), 13)) | {
            i + 1 for i in full.index[full["signal"] != "NONE"] if i >= 400}
        for n in sorted(cuts):
            part = df_60m.iloc[:n]
            cut  = signal_v2.generate_signals(part, _to_daily(part))    # today is unfinished
            pd.testing.assert_series_equal(cut.iloc[-1], full.iloc[n - 1])

    def test_gates_come_from_previous_day(self):
        out = signal_v2._map_previous_day([1, 2, 4], ["a", "b", "c"], [1, 2, 3, 4, 5])
        assert out == {2: "a", 3: "b", 4: "b", 5: "c"}

    @pytest.mark.parametrize("update, stop", [
        (update_trailing_sl_long, 0.0), (update_trailing_sl_short, 1e9)])
    def test_stop_ignores_the_bar_it_is_tested_on(self, update, stop):
        df_60m, _ = _market()
        highs, lows = df_60m["high"].to_numpy(), df_60m["low"].to_numpy()
        moved = 0
        for i in range(1, 300):
            h, l = highs.copy(), lows.copy()
            h[i:], l[i:] = 1e6, 1.0    # wreck bar i and everything after it
            expected = update(highs, lows, i, 0, stop)
            assert update(h, l, i, 0, stop) == expected
            moved += expected != stop
        assert moved > 0


@pytest.fixture
def frictionless(monkeypatch):
    """No slippage and no costs, so a test can check exact prices."""
    monkeypatch.setattr(bt, "SLIPPAGE_PTS", 0)
    monkeypatch.setattr(bt, "round_trip_cost", lambda *args, **kwargs: 0.0)


# ── Entry at the next open ─────────────────────────────────────────────────────

def _signals(bars, signal_at, direction, sl):
    """bars: list of (open, high, low, close), seven per day."""
    df = pd.DataFrame(bars, columns=["open", "high", "low", "close"], dtype=float)
    days = pd.date_range("2024-01-01", periods=len(df) // BARS_PER_DAY + 1, freq="B")
    df["date"] = [days[i // BARS_PER_DAY] + pd.Timedelta(hours=9 + i % BARS_PER_DAY, minutes=15)
                  for i in range(len(df))]
    df["gate0_state"] = "BULLISH_TREND" if direction == "LONG" else "BEARISH_TREND"
    df["signal"], df["path"], df["sl_level"], df["atr"] = "NONE", None, np.nan, 10.0
    df.loc[signal_at, ["signal", "path", "sl_level"]] = [direction, "TRENDING", sl]
    return df


class TestNextOpenEntry:
    FLAT = (100.0, 101.0, 99.0, 100.0)

    @pytest.fixture(autouse=True)
    def _frictionless(self, frictionless):
        pass

    def test_fills_at_next_open(self):
        sig = _signals([self.FLAT, (103, 104, 102, 103), self.FLAT], 0, "LONG", 90)
        trades, _, _ = bt.run_backtest(sig)
        assert trades.loc[0, "entry_price"] == 103
        assert trades.loc[0, "entry_date"] == sig.loc[1, "date"]

    def test_stop_can_be_hit_on_the_entry_bar(self):
        sig = _signals([self.FLAT, (100, 101, 89, 95), self.FLAT], 0, "LONG", 90)
        trades, _, _ = bt.run_backtest(sig)
        assert trades.loc[0, "exit_reason"] == "SL_HIT"
        assert trades.loc[0, "exit_date"] == sig.loc[1, "date"]

    @pytest.mark.parametrize("direction, sl, gap_open", [("LONG", 90, 88), ("SHORT", 110, 112)])
    def test_skipped_if_open_is_past_the_stop(self, direction, sl, gap_open):
        gap = (gap_open, gap_open + 1, gap_open - 1, gap_open)
        trades, summary, _ = bt.run_backtest(_signals([self.FLAT, gap, gap], 0, direction, sl))
        assert len(trades) == 0 and summary == {}

    def test_signal_on_last_bar_opens_nothing(self):
        trades, _, _ = bt.run_backtest(_signals([self.FLAT] * 3, 2, "LONG", 90))
        assert len(trades) == 0


# ── Metrics ────────────────────────────────────────────────────────────────────

class TestMetrics:
    @pytest.fixture
    def result(self, frictionless):
        """Long from 100: falls to 60 on day 2, recovers to 120 by day 3."""
        day1 = [(100, 101, 99, 100)] * 7
        day2 = [(60, 61, 59, 60)] * 7
        day3 = [(120, 121, 119, 120)] * 7
        sig = _signals(day1 + day2 + day3, 0, "LONG", 50)
        trades, summary, _ = bt.run_backtest(sig)
        return sig, trades, summary

    def test_daily_curve_includes_open_trade(self, result):
        sig, trades, _ = result
        pnl = np.array([0, -40, 20]) * bt.LOT_SIZE
        curve = bt.daily_equity_curve(sig, trades)
        np.testing.assert_allclose(curve, bt.INITIAL_EQUITY + pnl)

    def test_drawdown_counts_unrealised_loss(self, result):
        _, trades, summary = result
        assert len(trades) == 1 and trades.loc[0, "win"]
        assert summary["max_drawdown_abs"] == -40 * bt.LOT_SIZE

    def test_cagr_uses_calendar_time(self):
        curve = pd.Series([bt.INITIAL_EQUITY, 2 * bt.INITIAL_EQUITY],
                          index=pd.to_datetime(["2020-01-01", "2024-01-01"]))
        trades = pd.DataFrame({
            "win": [True], "pnl_rupees": [float(bt.INITIAL_EQUITY)], "direction": ["LONG"],
            "lots": [1], "bars_held": [1], "path": ["TRENDING"]})
        engine = bt.RiskEngine(initial_equity=bt.INITIAL_EQUITY, cfg=bt.RISK_CFG)
        summary = bt._compute_summary(trades, curve, engine)
        assert summary["cagr_pct"] == pytest.approx((2 ** 0.25 - 1) * 100, abs=0.05)


# ── Slippage, gapped stops and costs ───────────────────────────────────────────

class TestSlippage:
    FLAT = (100.0, 101.0, 99.0, 100.0)

    @pytest.fixture(autouse=True)
    def _no_costs(self, monkeypatch):
        monkeypatch.setattr(bt, "round_trip_cost", lambda *args, **kwargs: 0.0)

    @pytest.mark.parametrize("direction, sl, entry, exit_", [
        ("LONG", 90, 102, 98),      # pay more to buy, receive less to sell
        ("SHORT", 110, 98, 102)])   # receive less to sell, pay more to buy back
    def test_works_against_close_exits(self, direction, sl, entry, exit_):
        sig = _signals([self.FLAT] * 3, 0, direction, sl)
        trades, _, _ = bt.run_backtest(sig)    # closes at the end of the data
        assert trades.loc[0, ["entry_price", "exit_price"]].tolist() == [entry, exit_]
        assert trades.loc[0, "pnl_pts"] == -4

    def test_works_against_gate_exits(self):
        sig = _signals([self.FLAT] * 3, 0, "LONG", 90)
        sig.loc[2, "gate0_state"] = "RANGING"
        trades, _, _ = bt.run_backtest(sig)
        assert trades.loc[0, "exit_reason"] == "GATE0_FLIP"
        assert trades.loc[0, "exit_price"] == 98


class TestGappedStops:
    FLAT = (100.0, 101.0, 99.0, 100.0)

    @pytest.fixture(autouse=True)
    def _frictionless(self, frictionless):
        pass

    @pytest.mark.parametrize("direction, sl, bar, fill", [
        ("LONG",  90,  (85, 87, 84, 86),     85),   # opened below the stop
        ("SHORT", 110, (115, 116, 113, 114), 115),  # opened above the stop
        ("LONG",  90,  (100, 101, 89, 95),   90),   # touched during the bar
        ("SHORT", 110, (100, 111, 99, 105),  110)])
    def test_stop_fill(self, direction, sl, bar, fill):
        trades, _, _ = bt.run_backtest(_signals([self.FLAT, self.FLAT, bar], 0, direction, sl))
        assert trades.loc[0, "exit_reason"] == "SL_HIT"
        assert trades.loc[0, "exit_price"] == fill


class TestCosts:
    def test_formula(self):
        cost = bt.round_trip_cost("LONG", 25_000, 25_100, 1, "2025-01-10", "2025-01-12")
        assert cost == pytest.approx(0.00007 * 25_000 * 65 + 0.0002 * 25_100 * 65 + 47)

    @pytest.mark.parametrize("sell_date, rate", [
        ("2023-03-31", 0.0001), ("2023-04-01", 0.000125),
        ("2024-10-01", 0.0002), ("2026-04-01", 0.0005)])
    def test_stt_rate_by_date(self, sell_date, rate):
        assert bt._stt_sell_rate(sell_date) == rate

    def test_short_pays_stt_on_entry(self):
        # Sold short on 31 Mar 2026 at the old rate, bought back after the change
        cost = bt.round_trip_cost("SHORT", 24_000, 23_000, 1, "2026-03-31", "2026-04-02")
        assert cost == pytest.approx(0.00007 * 24_000 * 65 + 0.0002 * 24_000 * 65 + 47)

    def test_costs_come_out_of_pnl(self, monkeypatch):
        monkeypatch.setattr(bt, "SLIPPAGE_PTS", 0)
        bars = [(100.0, 101, 99, 100), (100.0, 101, 99, 100), (100.5, 101, 100, 100.5)]
        trades, _, _ = bt.run_backtest(_signals(bars, 0, "LONG", 50))    # wide stop: 1 lot
        t = trades.loc[0]
        assert t["lots"] == 1 and t["pnl_pts"] == 0.5
        assert t["pnl_rupees"] == pytest.approx(0.5 * 65 - t["costs_rupees"], abs=0.01)
        assert not t["win"]     # Rs 32.50 gross does not cover about Rs 47 of costs
