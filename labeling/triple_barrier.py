# labeling/triple_barrier.py
"""
Triple-Barrier Labeling — NIFTY daily bars
============================================
Labels each observation by the FIRST barrier touched:
  +1  → upper (profit-take) barrier hit
  -1  → lower (stop-loss) barrier hit
   0  → vertical (time) barrier hit; sign is the return at expiry

Configuration [pt, sl, t1] = [1, 1, 1]  (standard)

Dynamic vertical barrier:
  - Base horizon = max_bars (default 20 trading days)
  - If cumulative return < -early_exit_thresh  → close early (negative acceleration)
  - If cumulative return >  extend_thresh at mid-horizon → extend once by extend_mult
  This preserves big winning trades while cutting runaway losers.

Lower barrier source:  ATR-based volatility * sl_mult  (mirrors your gate2 SL logic)
Upper barrier source:  risk_reward_ratio * lower_barrier width  (default 1.5 R:R)
"""

from __future__ import annotations
import numpy as np
import pandas as pd


# ──────────────────────────────────────────────────────────
# ATR helper (matches your local compute_atr14 but on daily)
# ──────────────────────────────────────────────────────────
def _compute_daily_atr(df: pd.DataFrame, span: int = 14) -> pd.Series:
    """EWM ATR on daily OHLCV frame — same EWM logic as your local helper."""
    high = df['high']
    low  = df['low']
    prev_close = df['close'].shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low  - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.ewm(span=span, adjust=False).mean()


# ──────────────────────────────────────────────────────────
# events builder
# ──────────────────────────────────────────────────────────
def get_events(
    df_daily: pd.DataFrame,
    atr_span: int = 14,
    sl_atr_mult: float = 1.5,
    max_bars: int = 20,
) -> pd.DataFrame:
    """
    Build the events DataFrame required by apply_pt_sl_on_t1.

    Returns a DataFrame indexed by integer position with columns:
        t1    : integer bar index of vertical barrier
        trgt  : unit width of horizontal barriers (ATR-based)
        close : entry close price
        side  : +1 for long, -1 for short (neutral → +1, labels both directions)
    
    Note: side=+1 treats returns symmetrically (standard for classification).
    For directional labeling wire in your gate1 bias here.
    """
    atr = _compute_daily_atr(df_daily, span=atr_span)
    df  = df_daily.copy().reset_index(drop=True)
    df['atr'] = atr.values

    rows = []
    n = len(df)
    for i in range(n):
        if pd.isna(df.at[i, 'atr']):
            continue
        t1_bar = min(i + max_bars, n - 1)   # vertical barrier bar index
        rows.append({
            'bar_idx': i,
            'date':    df.at[i, 'date'],
            't1':      t1_bar,
            'trgt':    df.at[i, 'atr'] * sl_atr_mult,   # SL width in price pts
            'close':   df.at[i, 'close'],
            'side':    1,   # symmetric; swap to -1 for shorts when wiring gate1
        })

    events = pd.DataFrame(rows).set_index('bar_idx')
    return events


# ──────────────────────────────────────────────────────────
# Dynamic vertical barrier (return-aware horizon)
# ──────────────────────────────────────────────────────────
def _dynamic_t1(
    close_arr:         np.ndarray,
    entry_bar:         int,
    static_t1:         int,
    early_exit_thresh: float,   # fraction: e.g. -0.005 = -0.5% triggers early exit
    extend_thresh:     float,   # fraction: e.g. +0.008 = +0.8% mid-run → extend
    extend_mult:       float,   # e.g. 1.5 → extend horizon by 50%
) -> int:
    """
    Walk bar-by-bar from entry_bar to static_t1.
    Returns the effective t1 (may be earlier OR later than static_t1).

    Rules:
    - If cum_return < early_exit_thresh at ANY bar → collapse t1 to current bar
    - If cum_return > extend_thresh at the midpoint bar → extend t1 once
    Extended t1 is capped at len(close_arr) - 1.
    """
    n           = len(close_arr)
    entry_price = close_arr[entry_bar]
    mid_bar     = entry_bar + (static_t1 - entry_bar) // 2
    extended    = False
    effective_t1 = static_t1

    for bar in range(entry_bar + 1, static_t1 + 1):
        if bar >= n:
            break
        cum_ret = (close_arr[bar] / entry_price) - 1.0

        # Early loss exit
        if cum_ret < early_exit_thresh:
            return bar

        # Single extension on strong mid-run profit
        if not extended and bar == mid_bar and cum_ret > extend_thresh:
            extension     = int((static_t1 - entry_bar) * (extend_mult - 1.0))
            effective_t1  = min(static_t1 + extension, n - 1)
            extended      = True

    return effective_t1


# ──────────────────────────────────────────────────────────
# Core labeler — adapted from Lopez de Prado Snippet 3.2
# ──────────────────────────────────────────────────────────
def apply_pt_sl_on_t1(
    close:    pd.Series,           # daily close prices (integer-indexed)
    events:   pd.DataFrame,        # from get_events()
    pt_sl:    list[float],         # [pt_mult, sl_mult]; default [1.5, 1.0]
    molecule: list[int] | None = None,
    # Dynamic horizon params
    use_dynamic_t1:     bool  = True,
    early_exit_thresh:  float = -0.005,   # -0.5% → early vertical barrier
    extend_thresh:      float =  0.008,   # +0.8% at midpoint → extend horizon
    extend_mult:        float =  1.5,     # extend by 50%
) -> pd.DataFrame:
    """
    Apply profit-take / stop-loss barriers (+ dynamic vertical barrier).

    Returns DataFrame with columns [t1, sl, pt] containing the bar index
    at which each barrier was first touched (NaT-equivalent = np.nan).

    pt_sl[0] multiplies trgt → upper barrier width (profit-take)
    pt_sl[1] multiplies trgt → lower barrier width (stop-loss)
    """
    if molecule is None:
        molecule = events.index.tolist()

    events_ = events.loc[molecule]
    close_arr = close.values
    out = events_[['t1']].copy(deep=True).astype(float)

    # Build PT / SL threshold series
    pt = pt_sl[0] * events_['trgt'] if pt_sl[0] > 0 else pd.Series(np.nan, index=events_.index)
    sl = pt_sl[1] * events_['trgt'] if pt_sl[1] > 0 else pd.Series(np.nan, index=events_.index)

    for loc in events_.index:
        entry_bar  = int(loc)
        side       = events_.at[loc, 'side']
        static_t1  = int(events_.at[loc, 't1'])

        # ── Dynamic horizon adjustment ──
        if use_dynamic_t1:
            effective_t1 = _dynamic_t1(
                close_arr, entry_bar, static_t1,
                early_exit_thresh, extend_thresh, extend_mult,
            )
        else:
            effective_t1 = static_t1

        out.at[loc, 't1'] = effective_t1

        # ── Path returns ──
        path_closes = close_arr[entry_bar : effective_t1 + 1]
        if len(path_closes) < 2:
            continue
        path_ret = (path_closes / path_closes[0] - 1.0) * side   # directional returns

        # ── Earliest barrier touch ──
        pt_thresh = pt.get(loc, np.nan)
        sl_thresh = -sl.get(loc, np.nan)

        pt_hit = np.where(path_ret > pt_thresh)[0]
        sl_hit = np.where(path_ret < sl_thresh)[0]

        out.at[loc, 'pt'] = float(entry_bar + pt_hit[0]) if len(pt_hit) > 0 else np.nan
        out.at[loc, 'sl'] = float(entry_bar + sl_hit[0]) if len(sl_hit) > 0 else np.nan

    return out


# ──────────────────────────────────────────────────────────
# Label assigner
# ──────────────────────────────────────────────────────────
def get_labels(
    close:         pd.Series,
    events:        pd.DataFrame,
    touches:       pd.DataFrame,   # output of apply_pt_sl_on_t1
) -> pd.DataFrame:
    """
    Given barrier touch times, assign final labels.

    Label rules (Lopez de Prado ch. 3):
      +1  → pt touched first
      -1  → sl touched first
       0  → vertical (t1) touched first → use SIGN of return at t1
             (never hard-zero, preserves edge in trending moves)
    """
    close_arr = close.values
    out_rows  = []

    for loc in touches.index:
        t1_bar = touches.at[loc, 't1']
        pt_bar = touches.at[loc, 'pt']
        sl_bar = touches.at[loc, 'sl']

        # Build array of valid barriers only
        valid = {
            'pt': pt_bar if not np.isnan(pt_bar) else np.inf,
            'sl': sl_bar if not np.isnan(sl_bar) else np.inf,
            't1': float(t1_bar),
        }
        first_barrier = min(valid, key=valid.get)
        first_bar     = int(valid[first_barrier])

        entry_price = close_arr[int(loc)]
        exit_price  = close_arr[min(first_bar, len(close_arr) - 1)]
        ret         = exit_price / entry_price - 1.0

        if first_barrier == 'pt':
            label = 1
        elif first_barrier == 'sl':
            label = -1
        else:
            # Vertical barrier → sign of return (not hard 0)
            label = int(np.sign(ret)) if ret != 0 else 0

        out_rows.append({
            'bar_idx':    loc,
            'date':       events.at[loc, 'date'],
            'label_tb':   label,          # +1 / -1 / 0
            'ret':        round(ret, 6),
            'first_barrier': first_barrier,
            'exit_bar':   first_bar,
        })

    return pd.DataFrame(out_rows).set_index('bar_idx')