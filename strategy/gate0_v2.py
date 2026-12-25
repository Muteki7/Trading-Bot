"""
gate0_v2.py  –  HTF Correction Filter  (v11 hybrid)
=====================================================

What changed from v10 / gate0_v2.py
-------------------------------------
1. LOOKBACK = 4  (was 5 in v1, 2 in v10 – 4 is the middle ground)
   Warmup = 4*2 + 4 = 12 trading days (was 14 at lookback=5).

2. CORRECTION rule is v1's deep-overshoot rule only:
     BEARISH_TREND : SH[-1] > SH[-3]  →  CORRECTION
     BULLISH_TREND : SL[-1] < SL[-3]  →  CORRECTION
   Normal LH/LL continuation keeps the state in BEARISH/BULLISH_TREND.
   We do NOT flip to CORRECTION on every new LH/HL print (that was the
   v10 change that killed the edge by disabling Gate2 during pullbacks).

3. INDICATION filter kept identical to v1/gate0_v2.py:
     BEARISH_TREND : SH[-1] > SH[-2]  →  BULLISH_INDICATION
     BULLISH_TREND : SL[-1] < SL[-2]  →  BEARISH_INDICATION
   Confirmation / failure logic is unchanged (new SL/SH required;
   decisive close beyond prior swing level to declare failure).

State machine (7 states — unchanged from v1):
  BEARISH_TREND        : LH + LL sequence intact
  BULLISH_TREND        : HH + HL sequence intact
  BULLISH_INDICATION   : SH[-1] > SH[-2] while in BEARISH_TREND
                         (LH structure broken; waiting for HL to confirm)
  BEARISH_INDICATION   : SL[-1] < SL[-2] while in BULLISH_TREND
                         (HL structure broken; waiting for LH to confirm)
  CORRECTION           : deep structural overshoot inside a trend
  RANGING              : no clear directional structure

Transitions (bear side; bull side symmetric):
  BEARISH_TREND
      SH[-1] > SH[-3]              → CORRECTION          (deep overshoot)
      SH[-1] > SH[-2]              → BULLISH_INDICATION  (LH broken)
      else                         → stay BEARISH_TREND

  BULLISH_INDICATION
      new SL printed & SL[-1] > SL[-2]                  → BULLISH_TREND
      new SL printed & SL[-1] < SL[-2]
          AND close < SL[-2] * (1 - MARGIN)             → BEARISH_TREND
      else                                               → hold indication

  BULLISH_TREND
      SL[-1] < SL[-3]              → CORRECTION          (deep overshoot)
      SL[-1] < SL[-2]              → BEARISH_INDICATION  (HL broken)
      else                         → stay BULLISH_TREND

  BEARISH_INDICATION
      new SH printed & SH[-1] < SH[-2]                  → BEARISH_TREND
      new SH printed & SH[-1] > SH[-2]
          AND close > SH[-2] * (1 + MARGIN)             → BULLISH_TREND
      else                                               → hold indication

  CORRECTION
      SH declining AND SL declining                      → BEARISH_TREND
      SH rising    AND SL rising                         → BULLISH_TREND
      else                                               → RANGING

  RANGING
      SH declining AND SL declining                      → BEARISH_TREND
      SH rising    AND SL rising                         → BULLISH_TREND
      else                                               → stay RANGING
"""

import pandas as pd
import numpy as np

# ── Public state constants ─────────────────────────────────────────────────────
BEARISH_TREND      = "BEARISH_TREND"
BULLISH_TREND      = "BULLISH_TREND"
BULLISH_INDICATION = "BULLISH_INDICATION"
BEARISH_INDICATION = "BEARISH_INDICATION"
CORRECTION         = "CORRECTION"
RANGING            = "RANGING"

# ── Key parameter ──────────────────────────────────────────────────────────────
#DEFAULT_LOOKBACK = 4        # middle ground: v1=5, v10=2
DEFAULT_HISTORY  = 4        # min confirmed swings before classification starts

# Minimum body penetration to call an indication failure decisive
FAILURE_CLOSE_MARGIN = 0.001   # 0.1 %

# creating a normalized lookback series to deal with the type errors

def _normalize_lookback_config(lookback, index, name="DEFAULT_LOOKBACK") -> pd.Series:
    if isinstance(lookback, (int, np.integer, float, np.floating)):
        lb = pd.Series(int(lookback), index=index, dtype="int64")
    elif isinstance(lookback, pd.Series):
        lb = pd.Series(lookback).reset_index(drop=True)
        if len(lb) != len(index):
            raise ValueError(f"{name} length mismatch: {len(lb)} != {len(index)}")
        lb = pd.to_numeric(lb, errors="coerce")
        if lb.isna().any():
            bad_ix = lb[lb.isna()].index.tolist()[:10]
            raise ValueError(f"{name} has non-numeric/NaN values at rows {bad_ix}")
        lb.index = index
        lb = lb.astype("int64")
    else:
        raise TypeError(f"{name} must be int/float or pd.Series, got {type(lookback)}")

    if (lb < 1).any():
        raise ValueError(f"{name} must be >= 1")
    return lb


# ── Swing detection helpers ────────────────────────────────────────────────────

def find_swing_highs(series: pd.Series, DEFAULT_LOOKBACK) -> pd.Series:
    s = pd.to_numeric(series, errors="raise")
    highs = s.to_numpy(dtype=float)
    n = len(highs)
    is_sh = np.zeros(n, dtype=bool)
    lbs = _normalize_lookback_config(DEFAULT_LOOKBACK, s.index).to_numpy(dtype=int)

    for i in range(n):
        L = int(lbs[i])
        if i < L or i >= n - L:
            continue
        window = highs[i - L:i + L + 1]
        if highs[i] == window.max() and np.count_nonzero(window == highs[i]) == 1:
            is_sh[i] = True
    return pd.Series(is_sh, index=s.index)


def find_swing_lows(series: pd.Series, DEFAULT_LOOKBACK) -> pd.Series:
    s = pd.to_numeric(series, errors="raise")
    lows = s.to_numpy(dtype=float)
    n = len(lows)
    is_sl = np.zeros(n, dtype=bool)
    lbs = _normalize_lookback_config(DEFAULT_LOOKBACK, s.index).to_numpy(dtype=int)

    for i in range(n):
        L = int(lbs[i])
        if i < L or i >= n - L:
            continue
        window = lows[i - L:i + L + 1]
        if lows[i] == window.min() and np.count_nonzero(window == lows[i]) == 1:
            is_sl[i] = True
    return pd.Series(is_sl, index=s.index)


def confirmed_swing_values(is_swing, prices, lookback, i: int) -> np.ndarray:
    """
    Prices of the swings that are knowable once bar i has closed.

    A swing at bar j needs lookback[j] more bars after it before it is
    confirmed, so it only becomes visible at bar j + lookback[j].
    """
    j = np.flatnonzero(np.asarray(is_swing)[: i + 1])
    visible = j + np.asarray(lookback)[j] <= i
    return np.asarray(prices, dtype=float)[j[visible]]


# ── State machine ──────────────────────────────────────────────────────────────

def compute_gate0_states(
    df_daily: pd.DataFrame, #Change here required?
    DEFAULT_LOOKBACK = 4,
    history: int = DEFAULT_HISTORY,
) -> pd.Series:
    """
    Bar-by-bar Gate0 state machine.  The state at bar i uses only swings that
    are confirmed by the close of bar i, so it never looks ahead.

    Parameters
    ----------
    df_daily : daily OHLC DataFrame (must contain 'high', 'low', 'close')
    DEFAULT_LOOKBACK : swing detection lookback (bars each side); default 4
    history  : minimum confirmed swing points before classification starts
    """
    df = df_daily.copy().reset_index(drop=True)

    for col in ["high", "low", "close"]:
        df[col] = pd.to_numeric(df[col], errors="raise")

    lookback_s = _normalize_lookback_config(DEFAULT_LOOKBACK, df.index)
    df["is_sh"] = find_swing_highs(df["high"], lookback_s)
    df["is_sl"] = find_swing_lows(df["low"], lookback_s)

    closes = df["close"].to_numpy(dtype=float)
    states = []

    state = RANGING
    n_sh_at_indication = 0
    n_sl_at_indication = 0

    max_lb = int(lookback_s.max())
    warmup = int(max_lb * 2 + history)

    for i in range(len(df)):

        # ── Warmup: not enough bars to detect reliable swings ─────────────────
        if i < warmup:
            states.append(RANGING)
            continue

        sh_vals = confirmed_swing_values(df["is_sh"], df["high"], lookback_s, i)
        sl_vals = confirmed_swing_values(df["is_sl"], df["low"],  lookback_s, i)

        if len(sh_vals) < 2 or len(sl_vals) < 2:
            states.append(RANGING)
            continue

        close_i = closes[i]

        # ── BEARISH_TREND ──────────────────────────────────────────────────────
        if state == BEARISH_TREND:

            # Deep overshoot: SH breaks through two swings back → CORRECTION
            # (this is the v1 rule; normal LH/LL continuation stays in trend)
            if len(sh_vals) >= 3 and sh_vals[-1] > sh_vals[-3]:
                state = CORRECTION
                states.append(state)
                continue

            # LH structure broken → first reversal indication
            if sh_vals[-1] > sh_vals[-2]:
                state = BULLISH_INDICATION
                n_sh_at_indication = len(sh_vals)
                n_sl_at_indication = len(sl_vals)
                states.append(state)
                continue

            states.append(BEARISH_TREND)

        # ── BULLISH_INDICATION ─────────────────────────────────────────────────
        elif state == BULLISH_INDICATION:

            # Wait for a new swing low to appear after the indication bar
            if len(sl_vals) > n_sl_at_indication:
                last_sl = sl_vals[-1]
                prev_sl = sl_vals[-2] if len(sl_vals) >= 2 else last_sl

                if last_sl > prev_sl:
                    # Higher low confirmed → trend has flipped to BULLISH
                    state = BULLISH_TREND
                    states.append(state)
                    continue

                else:
                    # Lower low printed — decisive close below prior SL?
                    if close_i < prev_sl * (1 - FAILURE_CLOSE_MARGIN):
                        state = BEARISH_TREND   # indication failed; trend resumes
                        states.append(state)
                        continue

            # No new SL yet, or non-decisive close — hold indication
            states.append(BULLISH_INDICATION)

        # ── BULLISH_TREND ──────────────────────────────────────────────────────
        elif state == BULLISH_TREND:

            # Deep overshoot: SL breaks through two swings back → CORRECTION
            if len(sl_vals) >= 3 and sl_vals[-1] < sl_vals[-3]:
                state = CORRECTION
                states.append(state)
                continue

            # HL structure broken → first reversal indication
            if sl_vals[-1] < sl_vals[-2]:
                state = BEARISH_INDICATION
                n_sl_at_indication = len(sl_vals)
                n_sh_at_indication = len(sh_vals)
                states.append(state)
                continue

            states.append(BULLISH_TREND)

        # ── BEARISH_INDICATION ─────────────────────────────────────────────────
        elif state == BEARISH_INDICATION:

            # Wait for a new swing high to appear after the indication bar
            if len(sh_vals) > n_sh_at_indication:
                last_sh = sh_vals[-1]
                prev_sh = sh_vals[-2] if len(sh_vals) >= 2 else last_sh

                if last_sh < prev_sh:
                    # Lower high confirmed → trend has flipped to BEARISH
                    state = BEARISH_TREND
                    states.append(state)
                    continue

                else:
                    # Higher high printed — decisive close above prior SH?
                    if close_i > prev_sh * (1 + FAILURE_CLOSE_MARGIN):
                        state = BULLISH_TREND   # indication failed; trend resumes
                        states.append(state)
                        continue

            # No new SH yet, or non-decisive close — hold indication
            states.append(BEARISH_INDICATION)

        # ── CORRECTION ────────────────────────────────────────────────────────
        # Resolve using the same simple heuristic as v1:
        # all swings declining → bearish trend; all rising → bullish trend;
        # mixed → ranging.  CORRECTION is a transient state; we don't
        # re-enter CORRECTION from here (avoids the v10 oscillation problem).
        elif state == CORRECTION:
            sh_declining = sh_vals[-1] < sh_vals[-2]
            sl_declining = sl_vals[-1] < sl_vals[-2]
            sh_rising    = sh_vals[-1] > sh_vals[-2]
            sl_rising    = sl_vals[-1] > sl_vals[-2]

            if sh_declining and sl_declining:
                state = BEARISH_TREND
            elif sh_rising and sl_rising:
                state = BULLISH_TREND
            else:
                state = RANGING
            states.append(state)

        # ── RANGING ───────────────────────────────────────────────────────────
        else:
            sh_declining = sh_vals[-1] < sh_vals[-2]
            sl_declining = sl_vals[-1] < sl_vals[-2]
            sh_rising    = sh_vals[-1] > sh_vals[-2]
            sl_rising    = sl_vals[-1] > sl_vals[-2]

            if sh_declining and sl_declining:
                state = BEARISH_TREND
            elif sh_rising and sl_rising:
                state = BULLISH_TREND
            else:
                state = RANGING
            states.append(state)

    return pd.Series(states, index=df_daily.index, name="gate0_state")


# ── Convenience sets for Gate1 / other consumers ──────────────────────────────
BEARISH_STATES    = {BEARISH_TREND, BEARISH_INDICATION}
BULLISH_STATES    = {BULLISH_TREND, BULLISH_INDICATION}
NEUTRAL_STATES    = {RANGING, CORRECTION}
TRADEABLE_BEARISH = {BEARISH_TREND}       # only trade confirmed bear
TRADEABLE_BULLISH = {BULLISH_TREND}       # only trade confirmed bull
INDICATION_STATES = {BULLISH_INDICATION, BEARISH_INDICATION}


# ── CLI smoke test ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    sys.path.insert(0, "/home/user/trading")   # adjust to your project root
    from data.fetch_historical import load_daily
    dfd    = load_daily()
    states = compute_gate0_states(dfd)
    dfd["gate0_state"] = states
    print("\nGate0 state distribution (v11 — lookback=4):")
    print(dfd["gate0_state"].value_counts())
    print("\nSample (last 30 rows):")
    print(dfd[["date", "close", "gate0_state"]].tail(30).to_string())
