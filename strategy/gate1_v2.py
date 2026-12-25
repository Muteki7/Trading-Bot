"""
gate1_v3.py  –  HTF Bias Confirmation  (v11 hybrid)
====================================================

Changes from gate1_v2.py
-------------------------
• Imports from gate0_v2 (lookback=4 swing helpers instead of 5).
• Passes lookback=4 explicitly to find_swing_highs / find_swing_lows so that
  Gate1's LH/HL intactness check uses the same swing granularity as Gate0.
  In v10 this was accidentally set to 2 (too noisy), causing Gate1 to lose
  bias on small perturbations and grant it again late in moves.

Gate0 state → Gate1 bias mapping (unchanged):
──────────────────────────────────────────────
  BEARISH_TREND      : BEARISH       (if LH sequence intact)  else NO_BIAS
  BULLISH_TREND      : BULLISH       (if HL sequence intact)  else NO_BIAS
  BULLISH_INDICATION : BULLISH_WATCH (informational; Gate2 will not trade)
  BEARISH_INDICATION : BEARISH_WATCH (informational; Gate2 will not trade)
  CORRECTION/RANGING : NO_BIAS
"""

import pandas as pd

# Import swing helpers from gate0_v2 so both gates share the same functions
# and the same default lookback parameter.
from strategy.gate0_v2 import (
    find_swing_highs,
    find_swing_lows,
    confirmed_swing_values,
    _normalize_lookback_config
)


def compute_gate1_bias(
    df_daily: pd.DataFrame,
    gate0_states: pd.Series,
    DEFAULT_LOOKBACK = 4
) -> pd.Series:
    """
    Compute per-bar HTF bias for Gate2 consumption.

    Parameters
    ----------
    df_daily     : daily OHLC DataFrame
    gate0_states : output of compute_gate0_states()
    DEFAULT_LOOKBACK : swing lookback — must match Gate0 (default 4)
    """
    df = df_daily.copy().reset_index(drop=True)

    for col in ["high", "low"]:
        df[col] = pd.to_numeric(df[col], errors="raise")

    lookback_s = _normalize_lookback_config(DEFAULT_LOOKBACK, df.index)
    df["gate0"] = gate0_states.values
    df["is_sh"] = find_swing_highs(df["high"], lookback_s)
    df["is_sl"] = find_swing_lows(df["low"], lookback_s)

    biases = []

    for i in range(len(df)):
        gate0 = df.loc[i, "gate0"]

        if gate0 == "BEARISH_TREND":
            recent_sh = confirmed_swing_values(df["is_sh"], df["high"], lookback_s, i)
            lh_intact = len(recent_sh) >= 2 and recent_sh[-1] < recent_sh[-2]
            biases.append("BEARISH" if lh_intact else "NO_BIAS")

        elif gate0 == "BULLISH_TREND":
            recent_sl = confirmed_swing_values(df["is_sl"], df["low"], lookback_s, i)
            hl_intact = len(recent_sl) >= 2 and recent_sl[-1] > recent_sl[-2]
            biases.append("BULLISH" if hl_intact else "NO_BIAS")

        # Indication states: informational watch labels — NOT tradeable
        elif gate0 == "BULLISH_INDICATION":
            biases.append("BULLISH_WATCH")

        elif gate0 == "BEARISH_INDICATION":
            biases.append("BEARISH_WATCH")

        else:   # CORRECTION or RANGING
            biases.append("NO_BIAS")

    return pd.Series(biases, index=df_daily.index, name="gate1_bias")


# ── CLI smoke test ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from data.fetch_historical import load_daily
    from strategy.gate0_v2 import compute_gate0_states

    dfd = load_daily()
    g0  = compute_gate0_states(dfd)
    g1  = compute_gate1_bias(dfd, g0)
    dfd["gate0"] = g0
    dfd["gate1"] = g1

    print("\nGate0 distribution (lookback=4):")
    print(dfd["gate0"].value_counts())
    print("\nGate1 distribution (lookback=4):")
    print(dfd["gate1"].value_counts())
