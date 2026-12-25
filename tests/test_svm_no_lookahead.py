"""
tests/test_svm_no_lookahead.py  -  The SVM never sees the future
================================================================
Synthetic data only, except the two checks marked "real data".
Run with:  python -m pytest tests/test_svm_no_lookahead.py -v
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

import run_backtest_v3 as bt
from strategy.signal_v2 import LOOKBACKS, combine_lookbacks, generate_signals
from strategy.svm_features import FEATURES, build_features
from svm.make_labels import make_labels, pick
from svm.walk_forward import PREDICTIONS_CSV, uniqueness_weights, walk_forward
from tests.test_backtest_realism import _market, _signals

HORIZON, MIN_TRAIN, STEP = 20, 100, 40    # small, so the tests stay fast
WARM_UP = 331


def _wreck_after(df, last_good_day, seed=9):
    """Replace every price after last_good_day with a different random path."""
    out    = df.copy()
    future = (out["date"].dt.normalize() > last_good_day).to_numpy()
    noise  = np.exp(np.cumsum(np.random.default_rng(seed).normal(0.0002, 0.004, future.sum())))
    for col in ["open", "high", "low", "close"]:
        out.loc[future, col] = out.loc[future, col].to_numpy() * noise
    return out


def _wreck_both(df_60m, daily, day):
    """Wreck 60M bars after `day`, and rebuild the daily bars from them."""
    from tests.test_backtest_realism import _to_daily
    h = _wreck_after(df_60m, day)
    d = _to_daily(h)
    keep = d["date"] <= day
    pd.testing.assert_frame_equal(d[keep], daily[keep])
    return h, d


@pytest.fixture(scope="module")
def market():
    return _market(n_days=560)


@pytest.fixture(scope="module")
def labels(market):
    return make_labels(*market, horizon=HORIZON, first_day=WARM_UP, workers=1)


@pytest.fixture(scope="module")
def predictions(market, labels):
    return walk_forward(market[1], labels, HORIZON, MIN_TRAIN, STEP, n_jobs=1)


# ── 1. Labels ──────────────────────────────────────────────────────────────────

def test_labels_ignore_prices_after_their_end_date(market, labels):
    assert labels["label"].nunique() == 3
    assert (labels["label_end_date"] - labels["date"]).dt.days.min() >= HORIZON
    cutoff = labels["label_end_date"].iloc[90]
    again  = make_labels(*_wreck_both(*market, cutoff), horizon=HORIZON, first_day=WARM_UP, workers=1)
    done   = (labels["label_end_date"] <= cutoff).to_numpy()
    pd.testing.assert_frame_equal(again[done], labels[done])
    assert not again[~done].equals(labels[~done])      # the change really mattered


@pytest.mark.parametrize("scores, expected", [
    ({2: 10.0, 4: 5.0, 8: -1.0}, 2),
    ({2: 10.0, 4: 9.8, 8: -1.0}, None),       # too close to call
    ({2: -3.0, 4: np.nan, 8: -1.0}, None),    # nothing made money
    ({2: -3.0, 4: np.nan, 8: 1.0}, 8)])
def test_pick(scores, expected):
    assert pick(scores) == expected


# ── 2. Inputs ──────────────────────────────────────────────────────────────────

def test_inputs_ignore_later_data(market):
    daily = market[1]
    full  = build_features(daily)
    assert int(np.argmax(full[FEATURES].notna().all(axis=1))) == WARM_UP
    for n in (WARM_UP + 1, 400, 477, len(daily) - 1):
        pd.testing.assert_frame_equal(build_features(daily.iloc[:n]), full.iloc[:n])


# ── 3 and 4. Training and predictions ──────────────────────────────────────────

def test_training_uses_only_finished_labels(predictions):
    assert len(predictions) and predictions["retrain_date"].nunique() >= 3
    assert (predictions["last_label_end_date"] <= predictions["retrain_date"]).all()
    assert (predictions["retrain_date"] <= predictions["date"]).all()


def test_predictions_ignore_later_prices(market, predictions):
    """Wreck the future, redo everything from the raw prices, compare the past."""
    assert predictions["lookback"].nunique() > 1
    cutoff = predictions["date"].iloc[60]
    h, d   = _wreck_both(*market, cutoff)
    redone = walk_forward(d, make_labels(h, d, HORIZON, WARM_UP, workers=1),
                          HORIZON, MIN_TRAIN, STEP, n_jobs=1)
    past = (predictions["date"] <= cutoff).to_numpy()
    pd.testing.assert_frame_equal(redone[past], predictions[past])


def test_unfinished_labels_are_never_used(market):
    """Every day has a label here, so any label used too early would show up."""
    daily = market[1]
    dates = daily["date"]
    rng   = np.random.default_rng(1)
    dense = pd.DataFrame({"date": dates, "label": rng.choice(LOOKBACKS, len(dates))})
    preds = walk_forward(daily, dense, HORIZON, MIN_TRAIN, STEP, n_jobs=1)
    assert (preds["last_label_end_date"] == preds["retrain_date"]).all()

    for retrain in preds["retrain_date"].unique()[:2]:
        day     = int(np.flatnonzero(dates == retrain)[0])
        changed = dense.copy()
        late    = np.arange(len(dates)) + HORIZON > day       # not finished at this retraining
        changed.loc[late, "label"] = rng.choice(LOOKBACKS, late.sum())
        redone  = walk_forward(daily, changed, HORIZON, MIN_TRAIN, STEP, n_jobs=1)
        same    = (preds["retrain_date"] <= retrain).to_numpy()
        pd.testing.assert_frame_equal(redone[same], preds[same])
        assert not redone[~same].equals(preds[~same])         # later models do change


def test_uniqueness_weights():
    alone = uniqueness_weights(np.array([0, 50, 100]), 10)
    np.testing.assert_allclose(alone, 1.0)
    mixed = uniqueness_weights(np.array([0, 1, 100]), 10)     # the first two overlap
    assert mixed[2] > mixed[0] == pytest.approx(mixed[1])


@pytest.mark.skipif(not PREDICTIONS_CSV.exists(), reason="predictions not generated")
def test_saved_predictions_are_leak_free():                   # real data
    p = pd.read_csv(PREDICTIONS_CSV, parse_dates=["date", "retrain_date", "last_label_end_date"])
    assert (p["last_label_end_date"] <= p["retrain_date"]).all()
    assert (p["retrain_date"] <= p["date"]).all()
    assert p["lookback"].isin(LOOKBACKS).all() and p["date"].is_unique


# ── 5 and 6. Switching ─────────────────────────────────────────────────────────

def test_constant_series_equals_fixed_lookback(market):
    h, d  = market
    for lb in LOOKBACKS:
        fixed = generate_signals(h, d, DEFAULT_LOOKBACK=lb)
        same  = generate_signals(h, d, DEFAULT_LOOKBACK=pd.Series(lb, index=d.index))
        pd.testing.assert_frame_equal(same[fixed.columns], fixed)


def test_switch_takes_full_effect_next_day(market):
    h, d   = market
    chosen = pd.Series(np.where(np.arange(len(d)) < 300, 8, 2))
    out    = generate_signals(h, d, DEFAULT_LOOKBACK=chosen)
    before = (out["date"].dt.normalize() <= d["date"].iloc[300]).to_numpy()
    for part, lb in ((before, 8), (~before, 2)):
        fixed = generate_signals(h, d, DEFAULT_LOOKBACK=lb)
        pd.testing.assert_frame_equal(out.loc[part, fixed.columns], fixed[part])


def test_rejects_bad_lookbacks(market):
    h, d = market
    with pytest.raises(ValueError):
        generate_signals(h, d, DEFAULT_LOOKBACK=pd.Series(5, index=d.index))
    with pytest.raises(ValueError):
        generate_signals(h, d, DEFAULT_LOOKBACK=pd.Series([4, 4]))


@pytest.mark.parametrize("own_state, reason, exit_bar", [
    ("BULLISH_TREND", "END_OF_DATA", 4),     # only the new lookback has broken: stay in
    ("RANGING",       "GATE0_FLIP",  2)])    # its own lookback has broken: get out
def test_open_trade_keeps_its_lookback(own_state, reason, exit_bar):
    sig = _signals([(100.0, 101.0, 99.0, 100.0)] * 5, 0, "LONG", 90)
    sig["lookback"] = [8, 8, 2, 2, 2]
    sig["gate0_state_8"] = "BULLISH_TREND"
    sig["gate0_state_2"] = "RANGING"
    sig.loc[2:, "gate0_state"] = "RANGING"
    sig.loc[2:, "gate0_state_8"] = own_state
    trades, _, _ = bt.run_backtest(sig)
    assert trades.loc[0, ["lookback", "exit_reason"]].tolist() == [8, reason]
    assert trades.loc[0, "exit_date"] == sig.loc[exit_bar, "date"]


def test_stop_fills_before_a_gate_exit_on_the_same_bar():     # D9
    flat = (100.0, 101.0, 99.0, 100.0)
    sig  = _signals([flat, flat, (100, 101, 89, 95)], 0, "LONG", 90)
    sig.loc[2, "gate0_state"] = "RANGING"
    trades, _, _ = bt.run_backtest(sig)
    assert trades.loc[0, "exit_reason"] == "SL_HIT"
    assert trades.loc[0, "exit_price"] == 90 - bt.SLIPPAGE_PTS


def test_risk_engine_survives_negative_equity():
    engine = bt.RiskEngine(initial_equity=1000.0, cfg=bt.RISK_CFG)
    engine.update_after_trade(-1500.0)
    assert engine.snapshot()["lots_eq_cap_now"] == 0


# ── Predictions file ───────────────────────────────────────────────────────────

def test_missing_or_stale_predictions_are_an_error(tmp_path, market):
    d = market[1]
    with pytest.raises(FileNotFoundError):
        bt.load_svm_lookbacks(d, tmp_path / "none.csv")
    path = tmp_path / "p.csv"
    pd.DataFrame({"date": d["date"].iloc[500:-1], "lookback": 2}).to_csv(path, index=False)
    with pytest.raises(ValueError):
        bt.load_svm_lookbacks(d, path)


# ── 7. Regression ──────────────────────────────────────────────────────────────

def test_fixed_4_matches_plan_v1():                           # real data
    from data.fetch_historical import load_60m, load_daily
    _, summary, _ = bt.run_backtest(generate_signals(load_60m(), load_daily()))
    assert summary["total_trades"] == 176
    assert summary["cagr_pct"] == pytest.approx(9.63, abs=0.01)
    assert summary["max_drawdown_pct"] == pytest.approx(36.2, abs=0.05)
