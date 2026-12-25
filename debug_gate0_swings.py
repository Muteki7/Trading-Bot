"""
debug_gate0_swings.py — cleaner Gate0 diagnostic script
=======================================================

Purpose
-------
A readable diagnostic viewer for Gate0 that mirrors gate0_v2.py exactly,
but prints named swing levels / dates / trigger thresholds instead of
opaque SH[-1], SL[-2] style strings.

What it adds
------------
- latest / prior / third SH and SL levels, dates, bar indices
- HH/LH and HL/LL structure tags
- explicit indication trigger levels
- explicit confirmation / failure threshold levels
- optional SVM dynamic lookback injection to mirror signal_v2.py flow
- cleaner terminal sections
- writes 3 CSVs:
    1) debug_gate0_output.csv
    2) debug_gate0_transitions.csv
    3) debug_gate0_swings.csv
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

from data.kite_data import get_nifty_ohlc_daily
from strategy.gate0_v2 import (
    find_swing_highs,
    find_swing_lows,
    _normalize_lookback_config,
    BEARISH_TREND,
    BULLISH_TREND,
    BULLISH_INDICATION,
    BEARISH_INDICATION,
    CORRECTION,
    RANGING,
    FAILURE_CLOSE_MARGIN,
    DEFAULT_HISTORY,
)

try:
    from strategy.svm_predictor import predict_lookback
    SVM_AVAILABLE = True
except Exception:
    predict_lookback = None
    SVM_AVAILABLE = False


# ── config ────────────────────────────────────────────────────────────────────
USE_SVM_LOOKBACK = True
FALLBACK_LOOKBACK = 4
HISTORY = DEFAULT_HISTORY
PRINT_LAST_N = 30

OUTPUT_CSV = Path("debug_gate0_output.csv")
OUTPUT_TRANSITIONS_CSV = Path("debug_gate0_transitions.csv")
OUTPUT_SWINGS_CSV = Path("debug_gate0_swings.csv")


# ── helpers ───────────────────────────────────────────────────────────────────
def _r2(x):
    if x is None or pd.isna(x):
        return None
    return round(float(x), 2)


def _fmt_level(x):
    if x is None or pd.isna(x):
        return "NA"
    return f"{float(x):.2f}"


def _fmt_date(x):
    if x is None or pd.isna(x):
        return "NA"
    return str(pd.Timestamp(x).date())


def _high_relation(last_level, prior_level):
    if last_level is None or prior_level is None:
        return None
    if last_level > prior_level:
        return "HH"
    if last_level < prior_level:
        return "LH"
    return "EQH"


def _low_relation(last_level, prior_level):
    if last_level is None or prior_level is None:
        return None
    if last_level > prior_level:
        return "HL"
    if last_level < prior_level:
        return "LL"
    return "EQL"


def _extract_swing_snapshot(swings: pd.DataFrame, level_col: str, prefix: str) -> dict:
    out = {
        f"n_{prefix}": int(len(swings)),
        f"latest_{prefix}_bar": None,
        f"latest_{prefix}_date": None,
        f"latest_{prefix}_level": None,
        f"prior_{prefix}_bar": None,
        f"prior_{prefix}_date": None,
        f"prior_{prefix}_level": None,
        f"third_{prefix}_bar": None,
        f"third_{prefix}_date": None,
        f"third_{prefix}_level": None,
    }

    if len(swings) >= 1:
        row = swings.iloc[-1]
        out[f"latest_{prefix}_bar"] = int(row.name)
        out[f"latest_{prefix}_date"] = pd.Timestamp(row["date"]).date()
        out[f"latest_{prefix}_level"] = _r2(row[level_col])

    if len(swings) >= 2:
        row = swings.iloc[-2]
        out[f"prior_{prefix}_bar"] = int(row.name)
        out[f"prior_{prefix}_date"] = pd.Timestamp(row["date"]).date()
        out[f"prior_{prefix}_level"] = _r2(row[level_col])

    if len(swings) >= 3:
        row = swings.iloc[-3]
        out[f"third_{prefix}_bar"] = int(row.name)
        out[f"third_{prefix}_date"] = pd.Timestamp(row["date"]).date()
        out[f"third_{prefix}_level"] = _r2(row[level_col])

    return out


def _prepare_daily_df() -> pd.DataFrame:
    df = get_nifty_ohlc_daily().copy().reset_index(drop=True)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)

    numeric_cols = [c for c in ["open", "high", "low", "close"] if c in df.columns]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="raise")

    return df


def _attach_lookback(df: pd.DataFrame) -> pd.DataFrame:
    work = df.copy()
    work["date"] = pd.to_datetime(work["date"]).dt.normalize()

    if not USE_SVM_LOOKBACK:
        work["lookback_used"] = int(FALLBACK_LOOKBACK)
        work["lookback_class"] = f"FIXED_{int(FALLBACK_LOOKBACK)}"
        return work

    if not SVM_AVAILABLE:
        work["lookback_used"] = int(FALLBACK_LOOKBACK)
        work["lookback_class"] = f"FALLBACK_{int(FALLBACK_LOOKBACK)}"
        return work

    required = {"date", "open", "high", "low", "close"}
    if not required.issubset(work.columns):
        work["lookback_used"] = int(FALLBACK_LOOKBACK)
        work["lookback_class"] = f"FALLBACK_{int(FALLBACK_LOOKBACK)}"
        return work

    try:
        preddf = predict_lookback(work[["date", "open", "high", "low", "close"]].copy())
        preddf = preddf.copy()
        preddf["date"] = pd.to_datetime(preddf["date"]).dt.normalize()

        keep_cols = [c for c in ["date", "predictedlookback", "predictedlookbackclass"] if c in preddf.columns]
        preddf = preddf[keep_cols].drop_duplicates("date", keep="last").sort_values("date")

        work = work.merge(preddf, on="date", how="left")

        work["predictedlookback"] = (
            pd.to_numeric(work.get("predictedlookback"), errors="coerce")
            .ffill()
            .fillna(FALLBACK_LOOKBACK)
            .astype("int64")
        )

        if "predictedlookbackclass" in work.columns:
            work["predictedlookbackclass"] = work["predictedlookbackclass"].ffill()
        else:
            work["predictedlookbackclass"] = np.nan

        work["lookback_used"] = work["predictedlookback"].astype("int64")
        work["lookback_class"] = work["predictedlookbackclass"].fillna(
            "LB_" + work["lookback_used"].astype(str)
        )
        return work

    except Exception:
        work["lookback_used"] = int(FALLBACK_LOOKBACK)
        work["lookback_class"] = f"FALLBACK_{int(FALLBACK_LOOKBACK)}"
        return work


# ── fetch and prep data ───────────────────────────────────────────────────────
print("Fetching daily NIFTY data...")
df = _prepare_daily_df()
df = _attach_lookback(df)

print(
    f"  Got {len(df)} daily bars  "
    f"({df['date'].iloc[0].date()} → {df['date'].iloc[-1].date()})"
)

if USE_SVM_LOOKBACK:
    mode = "dynamic SVM lookback" if SVM_AVAILABLE else "fallback fixed lookback"
else:
    mode = "fixed lookback"

print(f"  Debug mode: {mode}")
print(f"  Fallback lookback: {FALLBACK_LOOKBACK}\n")


# ── build lookback Series exactly as compute_gate0_states() does ─────────────
lookback_s = _normalize_lookback_config(df["lookback_used"], df.index, name="lookback_used")
df["lookback_used"] = lookback_s.astype("int64")

# ── pre-compute confirmed swings over full series ────────────────────────────
df["is_sh"] = find_swing_highs(df["high"], lookback_s)
df["is_sl"] = find_swing_lows(df["low"], lookback_s)

closes = df["close"].to_numpy(dtype=float)
highs = df["high"].to_numpy(dtype=float)
lows = df["low"].to_numpy(dtype=float)

max_lb = int(lookback_s.max())
warmup = int(max_lb * 2 + HISTORY)


# ── state machine — mirrors compute_gate0_states() exactly ───────────────────
records = []
state = RANGING
n_sh_at_indication = 0
n_sl_at_indication = 0

for i in range(len(df)):
    row = df.iloc[i]
    state_before = state
    high_i = highs[i]
    low_i = lows[i]
    close_i = closes[i]

    # A swing at bar j is only visible from bar j + lookback[j] (as in gate0_v2.py)
    hist = df.iloc[: i + 1]
    hist = hist[np.arange(i + 1) + lookback_s.to_numpy()[: i + 1] <= i]

    sh_hist = hist.loc[hist["is_sh"], ["date", "high", "close", "lookback_used"]].copy()
    sl_hist = hist.loc[hist["is_sl"], ["date", "low", "close", "lookback_used"]].copy()

    sh_snapshot = _extract_swing_snapshot(sh_hist, "high", "sh")
    sl_snapshot = _extract_swing_snapshot(sl_hist, "low", "sl")

    last_sh = sh_snapshot["latest_sh_level"]
    prior_sh = sh_snapshot["prior_sh_level"]
    third_sh = sh_snapshot["third_sh_level"]

    last_sl = sl_snapshot["latest_sl_level"]
    prior_sl = sl_snapshot["prior_sl_level"]
    third_sl = sl_snapshot["third_sl_level"]

    high_structure = _high_relation(last_sh, prior_sh)
    low_structure = _low_relation(last_sl, prior_sl)

    if records:
        n_sh_prev = 0 if records[-1].get("n_sh") is None else int(records[-1]["n_sh"])
        n_sl_prev = 0 if records[-1].get("n_sl") is None else int(records[-1]["n_sl"])
    else:
        n_sh_prev = 0
        n_sl_prev = 0
    new_sh = len(sh_hist) > n_sh_prev
    new_sl = len(sl_hist) > n_sl_prev

    bullish_indication_break_above_level = prior_sh
    bearish_indication_break_below_level = prior_sl
    bear_correction_overshoot_above_level = third_sh
    bull_correction_overshoot_below_level = third_sl

    bullish_confirmation_hl_above_level = prior_sl
    bullish_failure_close_below = _r2(
        prior_sl * (1 - FAILURE_CLOSE_MARGIN)
    ) if prior_sl is not None else None

    bearish_confirmation_lh_below_level = prior_sh
    bearish_failure_close_above = _r2(
        prior_sh * (1 + FAILURE_CLOSE_MARGIN)
    ) if prior_sh is not None else None

    transition_reason = None

    # ── warmup ────────────────────────────────────────────────────────────────
    if i < warmup:
        warmup_sh = {k: None for k in sh_snapshot.keys() if k != "n_sh"}
        warmup_sl = {k: None for k in sl_snapshot.keys() if k != "n_sl"}

        records.append({
            "bar_idx": i,
            "date": row["date"].date(),
            "lookback_used": int(row["lookback_used"]),
            "lookback_class": row.get("lookback_class", None),
            "high": _r2(high_i),
            "low": _r2(low_i),
            "close": _r2(close_i),
            "is_sh": bool(row["is_sh"]),
            "is_sl": bool(row["is_sl"]),
            "n_sh": 0,
            "n_sl": 0,
            **warmup_sh,
            **warmup_sl,
            "high_structure": None,
            "low_structure": None,
            "new_sh": False,
            "new_sl": False,
            "bullish_indication_break_above_level": None,
            "bearish_indication_break_below_level": None,
            "bear_correction_overshoot_above_level": None,
            "bull_correction_overshoot_below_level": None,
            "bullish_confirmation_hl_above_level": None,
            "bullish_failure_close_below": None,
            "bearish_confirmation_lh_below_level": None,
            "bearish_failure_close_above": None,
            "state_before": "WARMUP",
            "state_after": RANGING,
            "state_changed": False,
            "transition_reason": f"Warmup: bar {i + 1} < required {warmup}",
        })
        continue

    # ── need at least 2 confirmed highs + lows to classify ───────────────────
    if len(sh_hist) < 2 or len(sl_hist) < 2:
        records.append({
            "bar_idx": i,
            "date": row["date"].date(),
            "lookback_used": int(row["lookback_used"]),
            "lookback_class": row.get("lookback_class", None),
            "high": _r2(high_i),
            "low": _r2(low_i),
            "close": _r2(close_i),
            "is_sh": bool(row["is_sh"]),
            "is_sl": bool(row["is_sl"]),
            "n_sh": len(sh_hist),
            "n_sl": len(sl_hist),
            **sh_snapshot,
            **sl_snapshot,
            "high_structure": high_structure,
            "low_structure": low_structure,
            "new_sh": new_sh,
            "new_sl": new_sl,
            "bullish_indication_break_above_level": bullish_indication_break_above_level,
            "bearish_indication_break_below_level": bearish_indication_break_below_level,
            "bear_correction_overshoot_above_level": bear_correction_overshoot_above_level,
            "bull_correction_overshoot_below_level": bull_correction_overshoot_below_level,
            "bullish_confirmation_hl_above_level": bullish_confirmation_hl_above_level,
            "bullish_failure_close_below": bullish_failure_close_below,
            "bearish_confirmation_lh_below_level": bearish_confirmation_lh_below_level,
            "bearish_failure_close_above": bearish_failure_close_above,
            "state_before": state_before,
            "state_after": RANGING,
            "state_changed": False,
            "transition_reason": "Insufficient confirmed swings: need at least 2 SH and 2 SL",
        })
        state = RANGING
        continue

    # ── state machine (identical transitions to gate0_v2.py) ─────────────────
    if state == BEARISH_TREND:
        if len(sh_hist) >= 3 and last_sh > third_sh:
            state = CORRECTION
            transition_reason = (
                f"BEARISH_TREND -> CORRECTION | latest SH {_fmt_level(last_sh)} "
                f"> third SH {_fmt_level(third_sh)}"
            )
        elif last_sh > prior_sh:
            state = BULLISH_INDICATION
            n_sh_at_indication = len(sh_hist)
            n_sl_at_indication = len(sl_hist)
            transition_reason = (
                f"BEARISH_TREND -> BULLISH_INDICATION | latest SH {_fmt_level(last_sh)} "
                f"> prior SH {_fmt_level(prior_sh)}"
            )
        else:
            transition_reason = (
                f"Hold BEARISH_TREND | latest SH {_fmt_level(last_sh)} "
                f"<= prior SH {_fmt_level(prior_sh)}"
            )

    elif state == BULLISH_INDICATION:
        if len(sl_hist) > n_sl_at_indication:
            _last_sl = last_sl
            _prev_sl = prior_sl

            if _last_sl > _prev_sl:
                state = BULLISH_TREND
                transition_reason = (
                    f"BULLISH_INDICATION -> BULLISH_TREND | new SL {_fmt_level(_last_sl)} "
                    f"> prior SL {_fmt_level(_prev_sl)}"
                )
            else:
                fail_level = _prev_sl * (1 - FAILURE_CLOSE_MARGIN)
                if close_i < fail_level:
                    state = BEARISH_TREND
                    transition_reason = (
                        f"BULLISH_INDICATION -> BEARISH_TREND | new SL {_fmt_level(_last_sl)} "
                        f"<= prior SL {_fmt_level(_prev_sl)} and close {_fmt_level(close_i)} "
                        f"< failure level {_fmt_level(fail_level)}"
                    )
                else:
                    transition_reason = (
                        f"Hold BULLISH_INDICATION | new SL {_fmt_level(_last_sl)} "
                        f"<= prior SL {_fmt_level(_prev_sl)} but close {_fmt_level(close_i)} "
                        f">= failure level {_fmt_level(fail_level)}"
                    )
        else:
            transition_reason = (
                f"Hold BULLISH_INDICATION | waiting for new SL after indication "
                f"(current SL count {len(sl_hist)}, indication SL count {n_sl_at_indication})"
            )

    elif state == BULLISH_TREND:
        if len(sl_hist) >= 3 and last_sl < third_sl:
            state = CORRECTION
            transition_reason = (
                f"BULLISH_TREND -> CORRECTION | latest SL {_fmt_level(last_sl)} "
                f"< third SL {_fmt_level(third_sl)}"
            )
        elif last_sl < prior_sl:
            state = BEARISH_INDICATION
            n_sl_at_indication = len(sl_hist)
            n_sh_at_indication = len(sh_hist)
            transition_reason = (
                f"BULLISH_TREND -> BEARISH_INDICATION | latest SL {_fmt_level(last_sl)} "
                f"< prior SL {_fmt_level(prior_sl)}"
            )
        else:
            transition_reason = (
                f"Hold BULLISH_TREND | latest SL {_fmt_level(last_sl)} "
                f">= prior SL {_fmt_level(prior_sl)}"
            )

    elif state == BEARISH_INDICATION:
        if len(sh_hist) > n_sh_at_indication:
            _last_sh = last_sh
            _prev_sh = prior_sh

            if _last_sh < _prev_sh:
                state = BEARISH_TREND
                transition_reason = (
                    f"BEARISH_INDICATION -> BEARISH_TREND | new SH {_fmt_level(_last_sh)} "
                    f"< prior SH {_fmt_level(_prev_sh)}"
                )
            else:
                fail_level = _prev_sh * (1 + FAILURE_CLOSE_MARGIN)
                if close_i > fail_level:
                    state = BULLISH_TREND
                    transition_reason = (
                        f"BEARISH_INDICATION -> BULLISH_TREND | new SH {_fmt_level(_last_sh)} "
                        f">= prior SH {_fmt_level(_prev_sh)} and close {_fmt_level(close_i)} "
                        f"> failure level {_fmt_level(fail_level)}"
                    )
                else:
                    transition_reason = (
                        f"Hold BEARISH_INDICATION | new SH {_fmt_level(_last_sh)} "
                        f">= prior SH {_fmt_level(_prev_sh)} but close {_fmt_level(close_i)} "
                        f"<= failure level {_fmt_level(fail_level)}"
                    )
        else:
            transition_reason = (
                f"Hold BEARISH_INDICATION | waiting for new SH after indication "
                f"(current SH count {len(sh_hist)}, indication SH count {n_sh_at_indication})"
            )

    elif state == CORRECTION:
        sh_declining = last_sh < prior_sh
        sl_declining = last_sl < prior_sl
        sh_rising = last_sh > prior_sh
        sl_rising = last_sl > prior_sl

        if sh_declining and sl_declining:
            state = BEARISH_TREND
            transition_reason = (
                f"CORRECTION -> BEARISH_TREND | SH {high_structure}, SL {low_structure}"
            )
        elif sh_rising and sl_rising:
            state = BULLISH_TREND
            transition_reason = (
                f"CORRECTION -> BULLISH_TREND | SH {high_structure}, SL {low_structure}"
            )
        else:
            state = RANGING
            transition_reason = (
                f"CORRECTION -> RANGING | mixed structure: SH {high_structure}, SL {low_structure}"
            )

    else:  # RANGING
        sh_declining = last_sh < prior_sh
        sl_declining = last_sl < prior_sl
        sh_rising = last_sh > prior_sh
        sl_rising = last_sl > prior_sl

        if sh_declining and sl_declining:
            state = BEARISH_TREND
            transition_reason = (
                f"RANGING -> BEARISH_TREND | SH {high_structure}, SL {low_structure}"
            )
        elif sh_rising and sl_rising:
            state = BULLISH_TREND
            transition_reason = (
                f"RANGING -> BULLISH_TREND | SH {high_structure}, SL {low_structure}"
            )
        else:
            state = RANGING
            transition_reason = (
                f"Hold RANGING | mixed structure: SH {high_structure}, SL {low_structure}"
            )

    records.append({
        "bar_idx": i,
        "date": row["date"].date(),
        "lookback_used": int(row["lookback_used"]),
        "lookback_class": row.get("lookback_class", None),
        "high": _r2(high_i),
        "low": _r2(low_i),
        "close": _r2(close_i),
        "is_sh": bool(row["is_sh"]),
        "is_sl": bool(row["is_sl"]),
        "n_sh": len(sh_hist),
        "n_sl": len(sl_hist),
        **sh_snapshot,
        **sl_snapshot,
        "high_structure": high_structure,
        "low_structure": low_structure,
        "new_sh": new_sh,
        "new_sl": new_sl,
        "bullish_indication_break_above_level": bullish_indication_break_above_level,
        "bearish_indication_break_below_level": bearish_indication_break_below_level,
        "bear_correction_overshoot_above_level": bear_correction_overshoot_above_level,
        "bull_correction_overshoot_below_level": bull_correction_overshoot_below_level,
        "bullish_confirmation_hl_above_level": bullish_confirmation_hl_above_level,
        "bullish_failure_close_below": bullish_failure_close_below,
        "bearish_confirmation_lh_below_level": bearish_confirmation_lh_below_level,
        "bearish_failure_close_above": bearish_failure_close_above,
        "state_before": state_before,
        "state_after": state,
        "state_changed": state != state_before,
        "transition_reason": transition_reason,
    })


# ── build output frames ───────────────────────────────────────────────────────
out = pd.DataFrame(records)

transitions = out.loc[out["state_changed"] == True, [
    "bar_idx",
    "date",
    "lookback_used",
    "lookback_class",
    "close",
    "state_before",
    "state_after",
    "transition_reason",
    "latest_sh_level",
    "prior_sh_level",
    "third_sh_level",
    "latest_sl_level",
    "prior_sl_level",
    "third_sl_level",
    "bullish_indication_break_above_level",
    "bearish_indication_break_below_level",
    "bear_correction_overshoot_above_level",
    "bull_correction_overshoot_below_level",
    "bullish_confirmation_hl_above_level",
    "bullish_failure_close_below",
    "bearish_confirmation_lh_below_level",
    "bearish_failure_close_above",
]].copy()

sh_bars = out.loc[out["is_sh"] == True, [
    "bar_idx",
    "date",
    "lookback_used",
    "lookback_class",
    "high",
    "close",
    "state_after",
    "high_structure",
    "prior_sh_level",
    "third_sh_level",
    "bullish_indication_break_above_level",
    "bear_correction_overshoot_above_level",
]].copy()
sh_bars.insert(1, "swing_type", "SH")
sh_bars = sh_bars.rename(columns={
    "high": "swing_level",
    "high_structure": "structure_tag",
})

sl_bars = out.loc[out["is_sl"] == True, [
    "bar_idx",
    "date",
    "lookback_used",
    "lookback_class",
    "low",
    "close",
    "state_after",
    "low_structure",
    "prior_sl_level",
    "third_sl_level",
    "bearish_indication_break_below_level",
    "bull_correction_overshoot_below_level",
]].copy()
sl_bars.insert(1, "swing_type", "SL")
sl_bars = sl_bars.rename(columns={
    "low": "swing_level",
    "low_structure": "structure_tag",
})

swings_all = pd.concat([sh_bars, sl_bars], ignore_index=True).sort_values(
    ["date", "bar_idx", "swing_type"]
).reset_index(drop=True)


# ── terminal output ───────────────────────────────────────────────────────────
print("=" * 150)
print("GATE0 DEBUG — CLEAN SWING / LEVEL VIEW")
print("=" * 150)
print(
    f"Rows={len(out)} | Warmup={warmup} | Max lookback={max_lb} | "
    f"History={HISTORY} | Failure close margin={FAILURE_CLOSE_MARGIN:.4f}"
)

latest = out.iloc[-1]
print("\nLATEST SNAPSHOT")
print("-" * 150)
print(
    f"Date={latest['date']} | Close={_fmt_level(latest['close'])} | "
    f"State={latest['state_after']} | Lookback={latest['lookback_used']} "
    f"({latest['lookback_class']})"
)
print(
    f"SH levels: latest={_fmt_level(latest['latest_sh_level'])} "
    f"({_fmt_date(latest['latest_sh_date'])}), "
    f"prior={_fmt_level(latest['prior_sh_level'])} "
    f"({_fmt_date(latest['prior_sh_date'])}), "
    f"third={_fmt_level(latest['third_sh_level'])} "
    f"({_fmt_date(latest['third_sh_date'])}) | structure={latest['high_structure']}"
)
print(
    f"SL levels: latest={_fmt_level(latest['latest_sl_level'])} "
    f"({_fmt_date(latest['latest_sl_date'])}), "
    f"prior={_fmt_level(latest['prior_sl_level'])} "
    f"({_fmt_date(latest['prior_sl_date'])}), "
    f"third={_fmt_level(latest['third_sl_level'])} "
    f"({_fmt_date(latest['third_sl_date'])}) | structure={latest['low_structure']}"
)
print(
    f"Watch levels: bull_break_above={_fmt_level(latest['bullish_indication_break_above_level'])} | "
    f"bear_break_below={_fmt_level(latest['bearish_indication_break_below_level'])} | "
    f"bear_corr_above={_fmt_level(latest['bear_correction_overshoot_above_level'])} | "
    f"bull_corr_below={_fmt_level(latest['bull_correction_overshoot_below_level'])}"
)
print(
    f"Indication thresholds: bull_confirm_hl_above={_fmt_level(latest['bullish_confirmation_hl_above_level'])} | "
    f"bull_fail_close_below={_fmt_level(latest['bullish_failure_close_below'])} | "
    f"bear_confirm_lh_below={_fmt_level(latest['bearish_confirmation_lh_below_level'])} | "
    f"bear_fail_close_above={_fmt_level(latest['bearish_failure_close_above'])}"
)
print(f"Reason: {latest['transition_reason']}")

display_cols = [
    "date",
    "lookback_used",
    "lookback_class",
    "high",
    "low",
    "close",
    "is_sh",
    "is_sl",
    "new_sh",
    "new_sl",
    "n_sh",
    "n_sl",
    "latest_sh_level",
    "prior_sh_level",
    "third_sh_level",
    "high_structure",
    "latest_sl_level",
    "prior_sl_level",
    "third_sl_level",
    "low_structure",
    "bullish_indication_break_above_level",
    "bearish_indication_break_below_level",
    "bear_correction_overshoot_above_level",
    "bull_correction_overshoot_below_level",
    "bullish_confirmation_hl_above_level",
    "bullish_failure_close_below",
    "bearish_confirmation_lh_below_level",
    "bearish_failure_close_above",
    "state_before",
    "state_after",
    "state_changed",
    "transition_reason",
]

print("\n" + "=" * 150)
print(f"LAST {PRINT_LAST_N} BARS")
print("=" * 150)
tail = out[display_cols].tail(PRINT_LAST_N)
with pd.option_context(
    "display.max_columns", None,
    "display.width", 260,
    "display.max_colwidth", 80,
    "display.max_rows", 100,
):
    print(tail.to_string(index=False))

print("\n" + "=" * 150)
print("STATE TRANSITIONS")
print("=" * 150)
if transitions.empty:
    print("No transitions found.")
else:
    with pd.option_context(
        "display.max_columns", None,
        "display.width", 260,
        "display.max_colwidth", 100,
        "display.max_rows", 200,
    ):
        print(transitions.to_string(index=False))

print("\n" + "=" * 90)
print("CONFIRMED SWING HIGHS")
print("=" * 90)
if sh_bars.empty:
    print("None.")
else:
    with pd.option_context("display.width", 220, "display.max_columns", None, "display.max_rows", 200):
        print(sh_bars.to_string(index=False))

print("\n" + "=" * 90)
print("CONFIRMED SWING LOWS")
print("=" * 90)
if sl_bars.empty:
    print("None.")
else:
    with pd.option_context("display.width", 220, "display.max_columns", None, "display.max_rows", 200):
        print(sl_bars.to_string(index=False))


# ── write csvs ────────────────────────────────────────────────────────────────
out.to_csv(OUTPUT_CSV, index=False)
transitions.to_csv(OUTPUT_TRANSITIONS_CSV, index=False)
swings_all.to_csv(OUTPUT_SWINGS_CSV, index=False)

print("\nSaved files:")
print(f"  - {OUTPUT_CSV} ({len(out)} rows)")
print(f"  - {OUTPUT_TRANSITIONS_CSV} ({len(transitions)} rows)")
print(f"  - {OUTPUT_SWINGS_CSV} ({len(swings_all)} rows)")
print()