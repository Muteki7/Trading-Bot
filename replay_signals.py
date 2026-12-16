"""
replay_signals.py – Offline replay backtest (out-of-sample trust test)
=======================================================================

Usage (from project root):
    python replay_signals.py [--from YYYY-MM-DD] [--to YYYY-MM-DD]

    Defaults to last 4 months of available data if no dates given.

What it does
------------
1. Fetches historical NIFTY daily + 60M OHLC via data.kite_data helpers.
2. Slices to the requested out-of-sample window.
3. Runs strategy.signal_v2.generate_signals(df_60m, df_daily) — which
   internally calls predict_lookback() if svm_lookback.pkl exists.
4. Simulates trades bar-by-bar with the SAME rules as ShadowTracker:
       - Entry on signal = LONG/SHORT with valid entry_price/sl_level/risk_pts
       - Trailing SL via strategy.trailing_sl.*
       - Exit priority:
           a. Gate0 flips to CORRECTION or RANGING  → close
           b. Price hits trailing SL                → close
           c. Max hold bars exceeded                → close
5. Uses strategy.risk_engine.RiskEngine to size lots dynamically.
6. Writes all closed trades to replay_trades.csv (points + rupees PnL).
7. Prints a human-readable summary to stdout.

NOTE: Completely separate from live_state.json and shadow_trades.csv.
      Never imports live.state_store or live.shadow_tracker.
"""

from __future__ import annotations

import argparse
import csv
import logging
import sys
from pathlib import Path
from typing import Optional, Dict, Any

import numpy as np
import pandas as pd

# ── Path setup ────────────────────────────────────────────────────────────────
# replay_signals.py lives at project root — parent IS the project root.
PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))

from data.kite_data import get_nifty_ohlc_daily, get_nifty_ohlc_60m
from strategy.signal_v2 import generate_signals
from strategy.trailing_sl import (
    update_trailing_sl_short,
    update_trailing_sl_long,
)
from strategy.risk_engine import RiskEngine, RiskConfig

log = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
)

# ── Backtest configuration ─────────────────────────────────────────────────────
LOT_SIZE      = 65       # NIFTY futures contract size (points → rupees)
MAX_HOLD_BARS = 100      # Max 60M bars to hold a position
INITIAL_EQUITY = 25_000  # Initial equity for RiskEngine (rupees)
TRADES_CSV    = Path("replay_trades.csv")

# How many months back to slice when no --from date is given.
DEFAULT_LOOKBACK_MONTHS = 4

TRADES_COLS = [
    "entry_date", "exit_date", "direction", "path",
    "entry_price", "exit_price", "initial_sl", "final_sl",
    "lots", "risk_pts", "atr_entry", "exit_reason",
    "bars_held", "minutes_held", "pnl_pts", "pnl_rupees",
]


# ── Data loading ───────────────────────────────────────────────────────────────

def load_history(
    from_date: Optional[str] = None,
    to_date:   Optional[str] = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Fetch full NIFTY OHLC history, then slice to the requested window.

    Parameters
    ----------
    from_date : str | None   e.g. "2025-01-01" — defaults to 4 months ago
    to_date   : str | None   e.g. "2025-04-30" — defaults to latest available
    """
    df_60m   = get_nifty_ohlc_60m()
    df_daily = get_nifty_ohlc_daily()

    for df in (df_60m, df_daily):
        df["date"] = pd.to_datetime(df["date"])
        df.sort_values("date", inplace=True)
        df.reset_index(drop=True, inplace=True)

    log.info(
        "Full history: %d daily bars (%s → %s), %d 60M bars",
        len(df_daily),
        df_daily["date"].min().date(),
        df_daily["date"].max().date(),
        len(df_60m),
    )

    # ── Resolve date window ───────────────────────────────────────────
    latest = df_daily["date"].max()

    if to_date is not None:
        end_dt = pd.Timestamp(to_date)
    else:
        end_dt = latest

    if from_date is not None:
        start_dt = pd.Timestamp(from_date)
    else:
        # Default: last DEFAULT_LOOKBACK_MONTHS of data
        start_dt = end_dt - pd.DateOffset(months=DEFAULT_LOOKBACK_MONTHS)

    log.info("Out-of-sample window: %s → %s", start_dt.date(), end_dt.date())

    # Gate0/1 needs warmup history before the test window starts.
    # We keep 252 daily bars before start_dt for indicator warmup,
    # then slice 60M to only the actual test window.
    WARMUP_DAYS = 252
    warmup_start = start_dt - pd.DateOffset(days=WARMUP_DAYS)

    df_daily_bt = df_daily[
        (df_daily["date"] >= warmup_start) &
        (df_daily["date"] <= end_dt)
    ].copy().reset_index(drop=True)

    df_60m_bt = df_60m[
        (df_60m["date"] >= start_dt) &
        (df_60m["date"] <= end_dt + pd.Timedelta(days=1))
    ].copy().reset_index(drop=True)

    log.info(
        "Sliced: %d daily bars (incl. %d warmup), %d 60M bars in test window",
        len(df_daily_bt),
        len(df_daily_bt[df_daily_bt["date"] < start_dt]),
        len(df_60m_bt),
    )

    return df_daily_bt, df_60m_bt


# ── Trade simulation ───────────────────────────────────────────────────────────

def simulate_trades(signals: pd.DataFrame) -> pd.DataFrame:
    """
    Replay the 60M signal stream bar-by-bar.

    Entry  : first bar where signal ∈ {LONG, SHORT} and risk params are valid.
    Exit   : Gate0 flip → CORRECTION/RANGING, SL hit, or MAX_HOLD.
    Sizing : RiskEngine (dynamic risk per trade).

    Returns
    -------
    pd.DataFrame  — one row per closed trade, columns = TRADES_COLS.
    """
    df = signals.copy().reset_index(drop=True)

    highs  = df["high"].values
    lows   = df["low"].values

    risk_engine = RiskEngine(initial_equity=INITIAL_EQUITY, cfg=RiskConfig())

    in_trade = False
    pos: Dict[str, Any] = {}
    trades: list[Dict[str, Any]] = []

    for i, row in df.iterrows():
        gate0 = row["gate0_state"]
        sig   = row["signal"]

        # ── Manage open position ─────────────────────────────────────────────
        if in_trade:
            pos["bars_held"] += 1
            direction  = pos["direction"]
            current_sl = float(pos["sl_level"])
            entry_idx  = pos["entry_idx"]

            # Recompute trailing SL
            if entry_idx is not None and i > entry_idx:
                if direction == "SHORT":
                    new_sl = update_trailing_sl_short(
                        highs, lows, i, entry_idx, current_sl
                    )
                else:
                    new_sl = update_trailing_sl_long(
                        highs, lows, i, entry_idx, current_sl
                    )
                pos["sl_level"] = float(new_sl)
                current_sl      = float(new_sl)

            exit_reason: Optional[str] = None
            exit_price:  Optional[float] = None

            # Priority 1: Gate0 regime flip
            if gate0 in ("CORRECTION", "RANGING"):
                exit_reason = f"GATE0_FLIP({gate0})"
                exit_price  = float(row["close"])

            # Priority 2: SL hit
            if exit_reason is None:
                sl_hit = (
                    (direction == "SHORT" and float(row["high"]) >= current_sl) or
                    (direction == "LONG"  and float(row["low"])  <= current_sl)
                )
                if sl_hit:
                    exit_reason = "SL_HIT"
                    exit_price  = current_sl

            # Priority 3: Max hold exceeded
            if exit_reason is None and pos["bars_held"] >= MAX_HOLD_BARS:
                exit_reason = "MAX_HOLD"
                exit_price  = float(row["close"])

            if exit_reason is not None and exit_price is not None:
                record = _close_trade(
                    pos=pos,
                    exit_price=exit_price,
                    exit_ts=str(row["date"]),
                    reason=exit_reason,
                    lot_size=LOT_SIZE,
                )
                trades.append(record)
                risk_engine.update_after_trade(record["pnl_rupees"])
                in_trade = False
                pos = {}
                # Mirror live behaviour: no new entry on the same exit bar.
                continue

            # Still in trade, no exit triggered.
            continue

        # ── No open trade: check for new entry ──────────────────────────────
        if sig not in ("SHORT", "LONG"):
            continue

        risk_pts    = float(row.get("risk_pts")    or 0.0)
        entry_price = float(row.get("entry_price") or 0.0)
        sl_level    = float(row.get("sl_level")    or 0.0)
        atr         = float(row.get("atr")         or 0.0)

        if risk_pts <= 0.0 or entry_price <= 0.0 or sl_level <= 0.0:
            log.debug(
                "Skipping signal at %s — invalid risk: "
                "risk_pts=%.3f entry=%.2f sl=%.2f",
                row["date"], risk_pts, entry_price, sl_level,
            )
            continue

        lots, _ = risk_engine.lots_for_signal(
            risk_pts=risk_pts,
            lot_size=LOT_SIZE,
            entry_price=entry_price,
            atr=atr,
        )
        lots = max(int(lots), 1)

        pos = {
            "direction":        sig,
            "path":             row["path"],
            "entry_price":      entry_price,
            "initial_sl":       sl_level,
            "sl_level":         sl_level,
            "entry_timestamp":  str(row["date"]),
            "entry_idx":        i,
            "bars_held":        0,
            "lots":             lots,
            "risk_pts":         risk_pts,
            "atr_entry":        atr,
        }
        in_trade = True

    # If still in trade at end of data, force-close at last bar's close.
    if in_trade and len(df) > 0:
        last = df.iloc[-1]
        record = _close_trade(
            pos=pos,
            exit_price=float(last["close"]),
            exit_ts=str(last["date"]),
            reason="END_OF_DATA",
            lot_size=LOT_SIZE,
        )
        trades.append(record)
        log.warning(
            "Force-closed open %s position at end of data: pnl_pts=%.2f",
            record["direction"], record["pnl_pts"],
        )

    return pd.DataFrame(trades, columns=TRADES_COLS)


def _close_trade(
    pos:        Dict[str, Any],
    exit_price: float,
    exit_ts:    str,
    reason:     str,
    lot_size:   float,
) -> Dict[str, Any]:
    """Compute PnL and return a complete trade record dict."""
    direction   = pos["direction"]
    entry_price = float(pos["entry_price"])
    lots        = int(pos["lots"])

    pnl_pts    = (entry_price - exit_price) if direction == "SHORT" else (exit_price - entry_price)
    pnl_rupees = pnl_pts * lot_size * lots

    return {
        "entry_date":   pos["entry_timestamp"],
        "exit_date":    exit_ts,
        "direction":    direction,
        "path":         pos["path"],
        "entry_price":  round(entry_price,        2),
        "exit_price":   round(float(exit_price),  2),
        "initial_sl":   round(float(pos["initial_sl"]), 2),
        "final_sl":     round(float(pos["sl_level"]),   2),
        "lots":         lots,
        "risk_pts":     round(float(pos["risk_pts"]),   3),
        "atr_entry":    round(float(pos["atr_entry"]),  3),
        "exit_reason":  reason,
        "bars_held":    int(pos["bars_held"]),
        "minutes_held": int(pos["bars_held"] * 60),
        "pnl_pts":      round(float(pnl_pts),    3),
        "pnl_rupees":   round(float(pnl_rupees), 2),
    }


# ── Output ─────────────────────────────────────────────────────────────────────

def write_trades_csv(trades_df: pd.DataFrame) -> None:
    if trades_df.empty:
        log.warning("No trades to write.")
        return
    with TRADES_CSV.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=TRADES_COLS)
        writer.writeheader()
        for _, row in trades_df.iterrows():
            writer.writerow({col: row[col] for col in TRADES_COLS})
    log.info("Wrote %d trades → %s", len(trades_df), TRADES_CSV)


def print_summary(trades_df: pd.DataFrame, signals: pd.DataFrame) -> None:
    """Print a concise out-of-sample performance summary to stdout."""
    sep = "=" * 62
    print(f"\n{sep}")
    print("  REPLAY BACKTEST SUMMARY")
    print(f"  Signal window : {signals['date'].min()} → {signals['date'].max()}")
    print(sep)

    if trades_df.empty:
        print("  ⚠  No trades generated.")
        print(sep)
        return

    n          = len(trades_df)
    wins       = trades_df[trades_df["pnl_pts"] > 0]
    losses     = trades_df[trades_df["pnl_pts"] <= 0]
    win_rate   = len(wins) / n * 100
    total_pts  = trades_df["pnl_pts"].sum()
    total_inr  = trades_df["pnl_rupees"].sum()
    avg_win    = wins["pnl_pts"].mean()   if len(wins)   > 0 else 0.0
    avg_loss   = losses["pnl_pts"].mean() if len(losses) > 0 else 0.0
    profit_factor = (
        wins["pnl_pts"].sum() / abs(losses["pnl_pts"].sum())
        if len(losses) > 0 and losses["pnl_pts"].sum() != 0
        else float("inf")
    )

    # Equity curve for drawdown
    equity = INITIAL_EQUITY + trades_df["pnl_rupees"].cumsum()
    peak   = equity.cummax()
    dd     = ((equity - peak) / peak * 100)
    max_dd = dd.min()

    print(f"  Total trades  : {n}")
    print(f"  Win rate      : {win_rate:.1f}%  ({len(wins)}W / {len(losses)}L)")
    print(f"  Total PnL     : {total_pts:+.1f} pts  |  ₹{total_inr:+,.0f}")
    print(f"  Avg win       : {avg_win:+.2f} pts")
    print(f"  Avg loss      : {avg_loss:+.2f} pts")
    print(f"  Profit factor : {profit_factor:.2f}")
    print(f"  Max drawdown  : {max_dd:.2f}%")
    print(f"  Final equity  : ₹{equity.iloc[-1]:,.0f}  (started ₹{INITIAL_EQUITY:,})")

    print(f"\n  Exit reasons:")
    for reason, cnt in trades_df["exit_reason"].value_counts().items():
        print(f"    {reason:<25} {cnt:>4} trades")

    print(f"\n  By direction:")
    for direction in ["LONG", "SHORT"]:
        sub = trades_df[trades_df["direction"] == direction]
        if sub.empty:
            continue
        print(f"    {direction:<6}  n={len(sub):>3}  "
              f"PnL={sub['pnl_pts'].sum():+.1f} pts  "
              f"WR={len(sub[sub['pnl_pts']>0])/len(sub)*100:.1f}%")

    print(f"\n  By path:")
    for path in trades_df["path"].dropna().unique():
        sub = trades_df[trades_df["path"] == path]
        print(f"    {path:<12}  n={len(sub):>3}  "
              f"PnL={sub['pnl_pts'].sum():+.1f} pts  "
              f"WR={len(sub[sub['pnl_pts']>0])/len(sub)*100:.1f}%")

    # SVM lookback class distribution if present in signals
    if "predictedlookbackclass" in signals.columns:
        print(f"\n  SVM lookback class distribution:")
        dist = signals.drop_duplicates("date", keep="last")["predictedlookbackclass"].value_counts()
        for cls, cnt in dist.items():
            print(f"    {cls:<8}  {cnt:>4} days  ({cnt/len(dist)*100:.1f}%)")

    print(sep)


# ── Entry point ────────────────────────────────────────────────────────────────

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Offline NIFTY signal replay — out-of-sample trust test"
    )
    parser.add_argument(
        "--from", dest="from_date", default=None,
        metavar="YYYY-MM-DD",
        help=f"Start of test window (default: {DEFAULT_LOOKBACK_MONTHS} months ago)",
    )
    parser.add_argument(
        "--to", dest="to_date", default=None,
        metavar="YYYY-MM-DD",
        help="End of test window (default: latest available data)",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()

    df_daily_bt, df_60m_bt = load_history(
        from_date=args.from_date,
        to_date=args.to_date,
    )

    log.info("Running Gate0→Gate1→Gate2 + SVM pipeline via generate_signals()...")
    signals = generate_signals(df_60m=df_60m_bt, df_daily=df_daily_bt)

    log.info(
        "Signal stream: %d rows  (%s → %s)",
        len(signals),
        signals["date"].min(),
        signals["date"].max(),
    )

    log.info("Simulating trades...")
    trades_df = simulate_trades(signals)
    log.info("Closed trades: %d", len(trades_df))

    write_trades_csv(trades_df)
    print_summary(trades_df, signals)


if __name__ == "__main__":
    main()