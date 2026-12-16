"""
live/shadow_tracker.py  –  Virtual position state machine
==========================================================
Shadow testing: system behaves EXACTLY like run_backtest_v3.py
in terms of position management, but no orders are placed.

How it works without real trades
---------------------------------
The ShadowTracker keeps a dict (_state) in memory AND on disk
(live_state.json) that holds the current virtual position:

    {"in_trade": true,
     "direction": "SHORT",
     "entry_price": 22450.0,
     "entry_timestamp": "2026-04-07 11:15:00",
     "sl_level": 22510.0,
     "initial_sl": 22510.0,
     "path": "TRENDING",
     "bars_held": 3}

On each new 60M bar:
  1. Trailing SL is recomputed using the same logic as backtest.
  2. If SL moved enough (≥ SL_MOVE_MIN_PTS), a Telegram alert fires.
  3. Exit conditions are checked in the same priority order as backtest:
       a. Gate0 flips CORRECTION/RANGING → close virtual trade
       b. high/low touches trailing SL   → close virtual trade
       c. bars_held >= MAX_HOLD_BARS     → close virtual trade
  4. On close: pnl_pts is logged to shadow_trades.csv and alert fires.

No trade is open → if a new signal fires on the current bar, the
virtual trade is opened (alert fires with entry + SL).

Since no manual trades are taken, nothing breaks.
The shadow_trades.csv is your week-1 analysis dataset.
"""

from __future__ import annotations
import csv
import logging
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from strategy.trailing_sl import update_trailing_sl_short, update_trailing_sl_long
from live.state_store import load_state, save_state
from live.alerts import send_alert

log = logging.getLogger(__name__)

MAX_HOLD_BARS   = 100     # must match run_backtest_v3.py
SL_MOVE_MIN_PTS = 0.5    # minimum SL shift to fire an alert (avoids spam)

SHADOW_LOG  = Path("shadow_trades.csv")
STATE_FILE  = Path("live_state.json")

_CSV_COLS = [
    "entry_date", "entry_price", "direction", "path",
    "initial_sl", "exit_date", "exit_price", "final_sl",
    "exit_reason", "bars_held", "pnl_pts",
]


class ShadowTracker:
    """One instance; call process_bar() on every new closed 60M candle."""

    def __init__(self, state_file: Path = STATE_FILE):
        self._sf    = state_file
        self._state = load_state(state_file)

    # ── Public ─────────────────────────────────────────────────────────────────

    def process_bar(
        self,
        row: pd.Series,
        df_60m: pd.DataFrame,
        gate0_state: str,
    ) -> None:
        """
        row         : latest bar from signals_df (has date, high, low, close,
                      signal, path, entry_price, sl_level)
        df_60m      : full 60M OHLC up to and including this bar
        gate0_state : Gate0 state string for this bar's trading date
        """
        if self._state.get("in_trade"):
            self._manage_open(row, df_60m, gate0_state)
        else:
            self._try_open(row)
        save_state(self._sf, self._state)

    def in_trade(self) -> bool:
        return bool(self._state.get("in_trade", False))

    # ── Open ───────────────────────────────────────────────────────────────────

    def _try_open(self, row: pd.Series) -> None:
        if row.get("signal") not in ("SHORT", "LONG"):
            return

        self._state = {
            "in_trade":        True,
            "direction":       row["signal"],
            "entry_price":     float(row["entry_price"]),
            "initial_sl":      float(row["sl_level"]),
            "sl_level":        float(row["sl_level"]),
            "path":            row["path"],
            "entry_timestamp": str(row["date"]),
            "bars_held":       0,
        }
        send_alert(
            f"🟢 [ENTRY] NIFTY {row['signal']} via {row['path']}\n"
            f"Entry : {row['entry_price']:.2f}\n"
            f"SL    : {row['sl_level']:.2f}\n"
            f"Gate0 : {row.get('gate0_state','?')}  "
            f"Gate1 : {row.get('gate1_bias','?')}\n"
            f"Time  : {row['date']}"
        )

    # ── Manage open position ───────────────────────────────────────────────────

    def _manage_open(
        self,
        row: pd.Series,
        df_60m: pd.DataFrame,
        gate0_state: str,
    ) -> None:
        self._state["bars_held"] = self._state.get("bars_held", 0) + 1
        direction  = self._state["direction"]
        current_sl = float(self._state["sl_level"])

        # ── 1. Update trailing SL ──────────────────────────────────────────────
        entry_bar = self._find_entry_bar(df_60m, self._state["entry_timestamp"])
        i         = len(df_60m) - 1

        if entry_bar is not None and i > entry_bar:
            highs = df_60m["high"].values
            lows  = df_60m["low"].values
            if direction == "SHORT":
                new_sl = update_trailing_sl_short(highs, lows, i, entry_bar, current_sl)
            else:
                new_sl = update_trailing_sl_long(highs, lows, i, entry_bar, current_sl)

            if abs(new_sl - current_sl) >= SL_MOVE_MIN_PTS:
                self._state["sl_level"] = new_sl
                send_alert(
                    f"🔄 [SL UPDATE] NIFTY {direction}\n"
                    f"SL : {current_sl:.2f} → {new_sl:.2f}\n"
                    f"Time : {row['date']}"
                )
                current_sl = new_sl

        # ── 2. Exit priority: Gate0 flip ───────────────────────────────────────
        if gate0_state in ("CORRECTION", "RANGING"):
            self._close(float(row["close"]), str(row["date"]),
                        f"GATE0_FLIP({gate0_state})")
            return

        # ── 3. Exit priority: SL hit ───────────────────────────────────────────
        sl_hit = (
            (direction == "SHORT" and float(row["high"]) >= current_sl) or
            (direction == "LONG"  and float(row["low"])  <= current_sl)
        )
        if sl_hit:
            self._close(current_sl, str(row["date"]), "SL_HIT")
            return

        # ── 4. Exit priority: max hold ─────────────────────────────────────────
        if self._state["bars_held"] >= MAX_HOLD_BARS:
            self._close(float(row["close"]), str(row["date"]), "MAX_HOLD")

    # ── Close ──────────────────────────────────────────────────────────────────

    def _close(self, exit_price: float, exit_date: str, reason: str) -> None:
        s          = self._state
        direction  = s["direction"]
        entry_price = float(s["entry_price"])
        pnl_pts    = (entry_price - exit_price if direction == "SHORT"
                      else exit_price - entry_price)

        emoji = {"SL_HIT": "🔴 [STOPPED OUT]",
                 "MAX_HOLD": "⏱️ [MAX HOLD]"}.get(
            reason, "⚠️ [GATE0 EXIT]" if "GATE0" in reason else "🏁 [EXIT]"
        )

        send_alert(
            f"{emoji} NIFTY {direction} ({s['path']})\n"
            f"Entry  : {entry_price:.2f}  [{s['entry_timestamp']}]\n"
            f"Exit   : {exit_price:.2f}  [{exit_date}]\n"
            f"Reason : {reason}\n"
            f"P&L pts: {pnl_pts:+.2f}\n"
            f"Bars   : {s['bars_held']}"
        )

        self._write_csv({
            "entry_date":  s["entry_timestamp"],
            "entry_price": round(entry_price, 2),
            "direction":   direction,
            "path":        s["path"],
            "initial_sl":  round(float(s["initial_sl"]), 2),
            "exit_date":   exit_date,
            "exit_price":  round(exit_price, 2),
            "final_sl":    round(float(s["sl_level"]), 2),
            "exit_reason": reason,
            "bars_held":   s["bars_held"],
            "pnl_pts":     round(pnl_pts, 2),
        })

        self._state = {"in_trade": False}

    # ── Helpers ────────────────────────────────────────────────────────────────

    @staticmethod
    def _find_entry_bar(df_60m: pd.DataFrame, entry_ts: str) -> Optional[int]:
        try:
            matches = df_60m.index[df_60m["date"] == pd.Timestamp(entry_ts)].tolist()
            return int(matches[0]) if matches else None
        except Exception:
            return None

    @staticmethod
    def _write_csv(record: dict) -> None:
        new_file = not SHADOW_LOG.exists()
        with SHADOW_LOG.open("a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=_CSV_COLS)
            if new_file:
                w.writeheader()
            w.writerow(record)