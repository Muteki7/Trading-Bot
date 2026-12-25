"""
run_backtest_v3.py  –  Strategy Backtester with Dynamic Risk Management
========================================================================
Changes from v2:
  • Integrates RiskEngine (Sharpe / Calmar / drawdown-based position sizing)
  • Lot count is dynamic per trade instead of a fixed global LOTS
  • Trade log gains: lots, equity_before, equity_after, trade_return,
    rolling_sharpe, rolling_calmar, current_dd_pct, risk_fraction
  • Equity curve is now capital-based (rupees), not just cumulative P&L
  • Summary extended with Sharpe, Calmar, and per-lot averages

Data source (backtest mode):
  Loads from  data/historical_cache/NIFTY_50_60minute.csv
               and data/historical_cache/NIFTY_50_day.csv
  via data.fetch_historical.  Place both CSVs in that folder before running.
  This keeps the live pipeline (kite_data.py) completely untouched.

Entry: a signal is only known once its bar has closed, so the trade opens at
the NEXT bar's open.  If that open is already at or past the stop, the trade
is skipped.

Fills: slippage always works against the trade, on entries and every exit.
If a bar opens already past the stop, the stop fills at that open, not at the
stop price.

Costs: a rough model of Zerodha NIFTY futures charges, subtracted from each
trade's rupee P&L.  See round_trip_cost().

Metrics: CAGR uses calendar dates.  Sharpe, Calmar and max drawdown use a daily
equity curve that includes the open trade's unrealised P&L.

Lookback: with --lookback svm (the default), each day's swing lookback comes
from the walk-forward predictions in data/svm/lookback_predictions.csv, and
trading starts once the first prediction exists.  A trade keeps the lookback it
was opened with, so a switch never closes an open trade.

Exit priority:
    1. Price hits trailing SL level       → stopped out
    2. Gate 0 flips to CORRECTION/RANGING → exit at the bar's close
    3. MAX_HOLD_BARS reached              → time-based exit
    4. End of data                        → force close
"""
import argparse
import sys
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path

# ── Ensure project root is on sys.path so all sub-packages resolve ─────────────
# run_backtest_v3.py lives at project root; this one insert is enough for:
#   data.fetch_historical, strategy.signal_v2, strategy.gate2_v2, etc.
PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))

from strategy.signal_v2    import generate_signals
from strategy.gate2_v2     import _swing_highs_idx, _swing_lows_idx, SWING_LOOKBACK
from strategy.risk_engine  import RiskEngine, RiskConfig
from strategy.trailing_sl  import update_trailing_sl_short, update_trailing_sl_long

# ── Fixed constants ────────────────────────────────────────────────────────────
LOT_SIZE        = 65       # NIFTY futures: 1 lot = 65 units
SLIPPAGE_PTS    = 2        # index points per fill, always against the trade
MAX_HOLD_BARS   = 200
TRADING_DAYS_PER_YEAR = 252   # annualises the daily Sharpe ratio

# ── Trading costs (rough model of Zerodha NIFTY futures charges) ──────────────
# Per round trip on a position of notional N = price x LOT_SIZE x lots:
#     cost = 0.007% x N  +  STT x sell-leg notional  +  Rs 47
COST_PCT_OF_NOTIONAL = 0.00007   # exchange charges, stamp duty, SEBI fee, GST on them
COST_FIXED_RUPEES    = 47.0      # Rs 20 brokerage per order (Rs 40 round trip) + 18% GST
STT_SELL_RATES = [               # (in force from, STT on the sell leg)
    ("1900-01-01", 0.0001),
    ("2023-04-01", 0.000125),
    ("2024-10-01", 0.0002),
    ("2026-04-01", 0.0005),
]

# ── Capital & risk parameters ──────────────────────────────────────────────────
INITIAL_EQUITY  = 150000  # ₹25,000 starting capital

RISK_CFG = RiskConfig(
    window_trades   = 30,
    q0              = 0.01,   # 1 % of equity as baseline risk
    sigma_target    = 0.20,    # 20 % annualised vol target
    trades_per_year = 60,
    s_ref           = 1.0,     # reference Sharpe
    alpha_s         = 0.5,
    m_s_min         = 0.25,
    m_s_max         = 2.0,
    d1              = 0.10,    # drawdown warning at 10 %
    d_max           = 0.25,    # halt new sizing at 25 %
    m_dd_min        = 0.0,     # 0 = pause trading at max drawdown
    c_ref           = 1.0,     # reference Calmar
    m_c_min         = 0.25,
    m_c_max         = 2.0,
    # ── Dynamic lot sizing (replaces fixed max_lots) ────────────────────
    min_lots             = 1,
    vol_floor_k          = 0.75,  # eff stop = max(SL_dist, 0.75 × ATR)
    lambda_max           = 5.0,   # max notional = 5 × equity
    equity_cap_base_lots = 10,    # lots cap at initial equity
    equity_cap_gamma     = 0.5,   # sub-linear growth: cap ∝ sqrt(equity)
)

OUTPUT_DIR = PROJECT_ROOT
SVM_PREDICTIONS = PROJECT_ROOT / "data" / "svm" / "lookback_predictions.csv"


# ── Core backtest loop ─────────────────────────────────────────────────────────

def run_backtest(signals: pd.DataFrame):
    df = signals.copy().reset_index(drop=True)

    opens  = df["open"].values
    highs  = df["high"].values
    lows   = df["low"].values

    # Initialise risk engine
    engine = RiskEngine(initial_equity=INITIAL_EQUITY, cfg=RISK_CFG)

    in_trade    = False
    pending     = None    # signal row waiting to be filled at the next open
    direction   = None
    entry_price = None
    sl_level    = None
    initial_sl  = None
    entry_bar   = None
    entry_date  = None
    entry_path  = None
    lookback    = None
    gate0_col   = "gate0_state"
    bars_held   = 0
    current_lots      = 1
    current_breakdown = {}
    equity_at_entry   = INITIAL_EQUITY

    trades = []

    for i in range(len(df)):
        row = df.iloc[i]

        # ── Fill the previous bar's signal at this bar's open ─────────────────
        if pending is not None:
            sig_row, pending = pending, None
            raw_entry = float(opens[i])
            risk_pts  = (sig_row["sl_level"] - raw_entry if sig_row["signal"] == "SHORT"
                         else raw_entry - sig_row["sl_level"])

            if risk_pts > 0:    # otherwise the open is already past the stop
                direction    = sig_row["signal"]
                initial_sl   = sig_row["sl_level"]
                sl_level     = initial_sl
                entry_bar    = i
                entry_date   = row["date"]
                entry_path   = sig_row["path"]
                # The trade keeps its own lookback, even if the SVM switches later
                lookback     = sig_row.get("lookback")
                gate0_col    = (f"gate0_state_{lookback}"
                                if f"gate0_state_{lookback}" in df.columns else "gate0_state")
                bars_held    = 0
                entry_price  = (raw_entry - SLIPPAGE_PTS if direction == "SHORT"
                                else raw_entry + SLIPPAGE_PTS)

                # Dynamic lot sizing via risk engine (3-constraint system)
                atr_signal = sig_row.get("atr", None)
                current_lots, current_breakdown = engine.lots_for_signal(
                    risk_pts    = float(risk_pts),
                    lot_size    = LOT_SIZE,
                    entry_price = raw_entry,
                    atr         = float(atr_signal) if atr_signal else float(risk_pts),
                )
                equity_at_entry = engine.equity
                in_trade = True

        # ── Manage open position ──────────────────────────────────────────────
        if in_trade:
            bars_held += 1

            # Update trailing SL
            if direction == "SHORT":
                sl_level = update_trailing_sl_short(highs, lows, i, entry_bar, sl_level)
            else:
                sl_level = update_trailing_sl_long(highs, lows, i, entry_bar, sl_level)

            # Exit 1: Trailing SL hit. It fills during the bar, before a close exit
            sl_hit = (direction == "SHORT" and row["high"] >= sl_level) or \
                     (direction == "LONG"  and row["low"]  <= sl_level)
            if sl_hit:
                # If the bar opened past the stop, the stop fills at that open
                if direction == "SHORT":
                    stop_fill = max(sl_level, float(opens[i]))
                else:
                    stop_fill = min(sl_level, float(opens[i]))
                exit_price  = (stop_fill + SLIPPAGE_PTS if direction == "SHORT"
                               else stop_fill - SLIPPAGE_PTS)
                pnl_pts     = (entry_price - exit_price if direction == "SHORT"
                               else exit_price - entry_price)
                trade = _close_trade(
                    engine, entry_date, entry_price, direction, entry_path,
                    row["date"], exit_price, "SL_HIT", pnl_pts,
                    bars_held, initial_sl, sl_level, current_lots, equity_at_entry,
                    current_breakdown, lookback)
                trades.append(trade)
                in_trade = False
                continue

            # Exit 2: Gate 0 correction/ranging, on the trade's own lookback
            if row[gate0_col] in ("CORRECTION", "RANGING"):
                exit_price  = (row["close"] + SLIPPAGE_PTS if direction == "SHORT"
                               else row["close"] - SLIPPAGE_PTS)
                pnl_pts     = (entry_price - exit_price if direction == "SHORT"
                               else exit_price - entry_price)
                trade = _close_trade(
                    engine, entry_date, entry_price, direction, entry_path,
                    row["date"], exit_price, "GATE0_FLIP", pnl_pts,
                    bars_held, initial_sl, sl_level, current_lots, equity_at_entry,
                    current_breakdown, lookback)
                trades.append(trade)
                in_trade = False
                continue

            # Exit 3: Max hold bars
            if bars_held >= MAX_HOLD_BARS:
                exit_price  = (row["close"] + SLIPPAGE_PTS if direction == "SHORT"
                               else row["close"] - SLIPPAGE_PTS)
                pnl_pts     = (entry_price - exit_price if direction == "SHORT"
                               else exit_price - entry_price)
                trade = _close_trade(
                    engine, entry_date, entry_price, direction, entry_path,
                    row["date"], exit_price, "MAX_HOLD", pnl_pts,
                    bars_held, initial_sl, sl_level, current_lots, equity_at_entry,
                    current_breakdown, lookback)
                trades.append(trade)
                in_trade = False
                continue

        # ── New signal: fill it at the next bar's open ────────────────────────
        if not in_trade and row["signal"] in ("SHORT", "LONG"):
            pending = row

    # Force close at end of data
    if in_trade:
        last = df.iloc[-1]
        exit_price = (last["close"] + SLIPPAGE_PTS if direction == "SHORT"
                      else last["close"] - SLIPPAGE_PTS)
        pnl_pts = (entry_price - exit_price if direction == "SHORT"
                   else exit_price - entry_price)
        trades.append(_close_trade(
            engine, entry_date, entry_price, direction, entry_path,
            last["date"], exit_price, "END_OF_DATA",
            pnl_pts, bars_held, initial_sl, sl_level,
            current_lots, equity_at_entry, current_breakdown, lookback))

    trades_df = pd.DataFrame(trades)
    summary   = (_compute_summary(trades_df, daily_equity_curve(df, trades_df), engine)
                 if len(trades_df) > 0 else {})
    return trades_df, summary, engine


def daily_equity_curve(signals: pd.DataFrame, trades: pd.DataFrame) -> pd.Series:
    """
    Account equity at each day's last 60M close, indexed by date.

    Closed trades count in full from their exit bar.  An open trade counts at
    its unrealised P&L, so losses show up before the trade is closed.
    """
    dates  = pd.to_datetime(signals["date"]).reset_index(drop=True)
    closes = signals["close"].to_numpy(dtype=float)
    equity = np.full(len(dates), float(INITIAL_EQUITY))

    for t in trades.itertuples():
        start = dates.searchsorted(pd.Timestamp(t.entry_date))
        end   = dates.searchsorted(pd.Timestamp(t.exit_date))
        sign  = 1 if t.direction == "LONG" else -1
        equity[start:end] += sign * (closes[start:end] - t.entry_price) * LOT_SIZE * t.lots
        equity[end:]      += t.pnl_rupees

    return pd.Series(equity, index=dates.dt.normalize()).groupby(level=0).last()


# ── Trade record helpers ───────────────────────────────────────────────────────

def _stt_sell_rate(sell_date) -> float:
    """STT rate on the sell leg in force on sell_date."""
    rate = STT_SELL_RATES[0][1]
    for start, r in STT_SELL_RATES:
        if pd.Timestamp(sell_date) >= pd.Timestamp(start):
            rate = r
    return rate


def round_trip_cost(direction, entry_price, exit_price, lots,
                    entry_date, exit_date) -> float:
    """
    Rough rupee cost of one round trip, using the model in Plan_v1.md (D4).

    The sell leg is the exit for a long and the entry for a short; STT uses
    the rate in force on that leg's date.
    """
    if direction == "LONG":
        sell_price, sell_date = exit_price, exit_date
    else:
        sell_price, sell_date = entry_price, entry_date
    notional = entry_price * LOT_SIZE * lots
    stt      = _stt_sell_rate(sell_date) * sell_price * LOT_SIZE * lots
    return COST_PCT_OF_NOTIONAL * notional + stt + COST_FIXED_RUPEES


def _close_trade(engine: RiskEngine,
                 entry_date, entry_price, direction, path,
                 exit_date, exit_price, reason, pnl_pts,
                 bars_held, initial_sl, final_sl,
                 lots, equity_before, lot_breakdown: dict,
                 lookback=None) -> dict:
    """Close trade, update engine, return log dict.  pnl_rupees is after costs."""
    costs      = round_trip_cost(direction, entry_price, exit_price, lots,
                                 entry_date, exit_date)
    pnl_rupees = pnl_pts * LOT_SIZE * lots - costs

    snap = engine.snapshot()   # BEFORE update
    engine.update_after_trade(pnl_rupees)

    return {
        "entry_date":       entry_date,
        "exit_date":        exit_date,
        "direction":        direction,
        "path":             path,
        "lookback":         lookback,
        "entry_price":      round(entry_price, 2),
        "exit_price":       round(exit_price,  2),
        "initial_sl":       round(initial_sl,  2) if initial_sl else None,
        "final_sl":         round(final_sl,    2) if final_sl   else None,
        "exit_reason":      reason,
        "bars_held":        bars_held,
        "lots":             lots,
        "pnl_pts":          round(pnl_pts,     2),
        "costs_rupees":     round(costs,       2),
        "pnl_rupees":       round(pnl_rupees,  2),
        "equity_before":    round(equity_before, 0),
        "equity_after":     round(engine.equity,  0),
        "trade_return_pct": round(pnl_rupees / equity_before * 100, 4)
                            if equity_before > 0 else 0.0,
        "win":              pnl_rupees > 0,    # net of costs
        # Risk-engine state at entry decision time
        "risk_fraction_q":  snap["q"],
        "rolling_sharpe":   snap["rolling_sharpe"],
        "rolling_calmar":   snap["rolling_calmar"],
        "dd_pct_at_entry":  snap["current_dd_pct"],
        "m_sharpe":         snap["m_sharpe"],
        "m_dd":             snap["m_dd"],
        "m_calmar":         snap["m_calmar"],
        # Lot-sizing breakdown
        "lots_risk":        lot_breakdown.get("lots_risk"),
        "lots_leverage":    lot_breakdown.get("lots_leverage"),
        "lots_eq_cap":      lot_breakdown.get("lots_eq_cap"),
        "binding_constraint": lot_breakdown.get("binding"),
        "risk_pts_raw":     lot_breakdown.get("risk_pts_raw"),
        "risk_pts_eff":     lot_breakdown.get("risk_pts_eff"),
        "atr_at_entry":     lot_breakdown.get("atr"),
    }


# ── Summary statistics ─────────────────────────────────────────────────────────

def _compute_summary(trades: pd.DataFrame, daily_equity: pd.Series,
                     engine: RiskEngine) -> dict:
    wins   = trades[trades["win"] == True]
    losses = trades[trades["win"] == False]

    total_pnl   = trades["pnl_rupees"].sum()
    win_rate    = len(wins) / len(trades) * 100
    avg_win     = wins["pnl_rupees"].mean()   if len(wins)   > 0 else 0
    avg_loss    = losses["pnl_rupees"].mean() if len(losses) > 0 else 0
    gross_win   = wins["pnl_rupees"].sum()
    gross_loss  = losses["pnl_rupees"].sum()
    pf = (gross_win / abs(gross_loss)
          if len(losses) > 0 and gross_loss != 0 else np.inf)

    # Daily equity curve, starting from the initial capital
    equity_curve = np.r_[float(INITIAL_EQUITY), daily_equity.to_numpy(dtype=float)]
    peaks        = np.maximum.accumulate(equity_curve)
    max_dd_pct   = float((1.0 - equity_curve / peaks).max() * 100)
    max_dd_abs   = float((equity_curve - peaks).min())

    # Sharpe (annualised from daily returns, zero risk-free rate)
    returns     = equity_curve[1:] / equity_curve[:-1] - 1.0
    ret_std     = returns.std(ddof=1) if len(returns) > 1 else 0.0
    sharpe_full = float(returns.mean() / ret_std * np.sqrt(TRADING_DAYS_PER_YEAR)) \
                  if ret_std > 1e-9 else 0.0

    # CAGR over calendar time, and Calmar
    years  = (daily_equity.index[-1] - daily_equity.index[0]).days / 365.25
    growth = equity_curve[-1] / INITIAL_EQUITY
    if years <= 0:
        cagr = 0.0
    elif growth <= 0:
        cagr = -1.0    # account wiped out
    else:
        cagr = growth ** (1.0 / years) - 1.0
    calmar_full = cagr / (max_dd_pct / 100.0) if max_dd_pct > 0 else np.inf

    by_dir = trades.groupby("direction").agg(
        n=("pnl_rupees",   "count"),
        pnl=("pnl_rupees", "sum"),
        wr=("win",         "mean"),
        avg_lots=("lots",  "mean"),
    ).round(2)

    return {
        "total_trades":       len(trades),
        "wins":               len(wins),
        "losses":             len(losses),
        "win_rate_pct":       round(win_rate, 1),
        "total_pnl":          round(total_pnl, 0),
        "avg_win":            round(avg_win, 0),
        "avg_loss":           round(avg_loss, 0),
        "profit_factor":      round(pf, 2),
        "max_drawdown_abs":   round(max_dd_abs, 0),
        "max_drawdown_pct":   round(max_dd_pct, 2),
        "initial_equity":     INITIAL_EQUITY,
        "final_equity":       round(engine.equity, 0),
        "cagr_pct":           round(cagr * 100, 2),
        "sharpe_ratio":       round(sharpe_full, 3),
        "calmar_ratio":       round(calmar_full, 3),
        "avg_bars_held":      round(trades["bars_held"].mean(), 1),
        "avg_lots":           round(trades["lots"].mean(), 2),
        "short_trades":       int(by_dir.loc["SHORT", "n"])   if "SHORT" in by_dir.index else 0,
        "long_trades":        int(by_dir.loc["LONG",  "n"])   if "LONG"  in by_dir.index else 0,
        "short_pnl":          round(float(by_dir.loc["SHORT", "pnl"]), 0) if "SHORT" in by_dir.index else 0,
        "long_pnl":           round(float(by_dir.loc["LONG",  "pnl"]), 0) if "LONG"  in by_dir.index else 0,
        "short_avg_lots":     round(float(by_dir.loc["SHORT", "avg_lots"]), 2) if "SHORT" in by_dir.index else 0,
        "long_avg_lots":      round(float(by_dir.loc["LONG",  "avg_lots"]), 2) if "LONG"  in by_dir.index else 0,
        "trending_trades":    (trades["path"] == "TRENDING").sum(),
        "breakout_trades":    (trades["path"] == "BREAKOUT").sum(),
    }


# ── Plotting ───────────────────────────────────────────────────────────────────

def plot_results(trades: pd.DataFrame, daily_equity: pd.Series, summary: dict,
                 output_path: Path):
    fig, axes = plt.subplots(4, 1, figsize=(15, 14))
    fig.patch.set_facecolor("#1a1a18")
    for ax in axes:
        ax.set_facecolor("#1a1a18")
        ax.tick_params(colors="#9c9a92")
        for spine in ["bottom", "left"]:
            ax.spines[spine].set_color("#444441")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    GREEN, RED, AMBER, BLUE = "#1D9E75", "#E24B4A", "#EF9F27", "#378ADD"
    PURPLE = "#9B59B6"

    # ── Panel 0: Equity curve ─────────────────────────────────────────────────
    eq = daily_equity.to_numpy(dtype=float)
    eq_dates = daily_equity.index
    ax = axes[0]
    ax.plot(eq_dates, eq, color=GREEN, linewidth=1.5)
    ax.axhline(INITIAL_EQUITY, color="#444441", linewidth=0.8, linestyle="--")
    ax.fill_between(eq_dates, eq, INITIAL_EQUITY,
                    where=eq >= INITIAL_EQUITY, alpha=0.15, color=GREEN)
    ax.fill_between(eq_dates, eq, INITIAL_EQUITY,
                    where=eq  < INITIAL_EQUITY, alpha=0.15, color=RED)
    ax.set_title("Equity Curve (₹) — Dynamic Lot Sizing", color="#e8e6df", fontsize=11)
    ax.set_ylabel("Account Equity (₹)", color="#9c9a92")

    # ── Panel 1: Per-trade P&L bars ───────────────────────────────────────────
    colors = []
    for _, r in trades.iterrows():
        if r["win"] and r["direction"] == "SHORT":   colors.append(GREEN)
        elif r["win"] and r["direction"] == "LONG":  colors.append(BLUE)
        elif not r["win"] and r["direction"] == "SHORT": colors.append(RED)
        else: colors.append(AMBER)
    axes[1].bar(range(len(trades)), trades["pnl_rupees"], color=colors, width=0.7)
    axes[1].axhline(0, color="#444441", linewidth=0.8)
    axes[1].set_title("Trade P&L — green=SHORT win  blue=LONG win", color="#e8e6df", fontsize=11)
    axes[1].set_ylabel("P&L per trade (₹)", color="#9c9a92")

    # ── Panel 2: Drawdown ─────────────────────────────────────────────────────
    peaks = np.maximum.accumulate(np.maximum(eq, INITIAL_EQUITY))
    dd    = eq - peaks
    axes[2].fill_between(eq_dates, dd, 0, color=RED, alpha=0.4)
    axes[2].plot(eq_dates, dd, color=RED, linewidth=1)
    axes[2].axhline(-INITIAL_EQUITY * 0.10, color=AMBER, linewidth=0.8,
                    linestyle="--", label="10 % warn")
    axes[2].axhline(-INITIAL_EQUITY * 0.25, color=RED,   linewidth=0.8,
                    linestyle="--", label="25 % halt")
    axes[2].legend(fontsize=8, facecolor="#2c2c2a", labelcolor="#9c9a92")
    axes[2].set_title("Drawdown (₹), daily, open trades included", color="#e8e6df", fontsize=11)
    axes[2].set_ylabel("Drawdown (₹)", color="#9c9a92")

    # ── Panel 3: Lot sizes & rolling Sharpe ───────────────────────────────────
    ax3 = axes[3]
    ax3.bar(range(len(trades)), trades["lots"], color=PURPLE, alpha=0.7, width=0.7,
            label="Lots")
    ax3.set_ylabel("Lot size", color="#9c9a92")
    ax3.set_title("Dynamic Lot Sizing & Rolling Sharpe", color="#e8e6df", fontsize=11)

    ax3b = ax3.twinx()
    sharpe_vals = trades["rolling_sharpe"].fillna(0)
    ax3b.plot(range(len(trades)), sharpe_vals, color=AMBER, linewidth=1.2,
              label="Rolling Sharpe")
    ax3b.axhline(RISK_CFG.s_ref, color=GREEN, linewidth=0.8, linestyle="--",
                 label=f"S_ref={RISK_CFG.s_ref}")
    ax3b.axhline(0, color="#444441", linewidth=0.6)
    ax3b.set_ylabel("Rolling Sharpe", color="#9c9a92")
    ax3b.tick_params(colors="#9c9a92")
    ax3b.spines["right"].set_color("#444441")
    ax3b.spines["top"].set_visible(False)

    lines1, labels1 = ax3.get_legend_handles_labels()
    lines2, labels2 = ax3b.get_legend_handles_labels()
    ax3.legend(lines1 + lines2, labels1 + labels2,
               fontsize=8, facecolor="#2c2c2a", labelcolor="#9c9a92")

    # ── Footer summary ────────────────────────────────────────────────────────
    summary_text = (
        f"Trades: {summary['total_trades']} (S:{summary['short_trades']} L:{summary['long_trades']})  |  "
        f"Win Rate: {summary['win_rate_pct']}%  |  "
        f"Total P&L: ₹{summary['total_pnl']:,.0f}  |  "
        f"PF: {summary['profit_factor']}  |  "
        f"Sharpe: {summary['sharpe_ratio']}  |  "
        f"Calmar: {summary['calmar_ratio']}  |  "
        f"CAGR: {summary['cagr_pct']}%  |  "
        f"MaxDD: {summary['max_drawdown_pct']}%  |  "
        f"Avg Lots: {summary['avg_lots']}"
    )
    fig.text(0.5, 0.005, summary_text, ha="center", fontsize=8.5, color="#9c9a92",
             bbox=dict(boxstyle="round,pad=0.3", facecolor="#2c2c2a", edgecolor="#444441"))

    plt.tight_layout(rect=[0, 0.025, 1, 1])
    plt.savefig(output_path, dpi=150, bbox_inches="tight", facecolor="#1a1a18")
    plt.close()
    print(f"Chart saved → {output_path}")


# ── Entry point ────────────────────────────────────────────────────────────────

def load_svm_lookbacks(df_daily: pd.DataFrame, path: Path = SVM_PREDICTIONS):
    """
    Walk-forward lookback for each daily bar, and the first prediction date.

    Days before the first prediction get lookback 4.  They only fill the
    Series: trading starts after the first prediction.
    """
    if not Path(path).exists():
        raise FileNotFoundError(
            f"{path} not found. Run svm/make_labels.py and svm/walk_forward.py first, "
            f"or pass a fixed lookback such as --lookback 4.")
    preds = pd.read_csv(path, parse_dates=["date"])
    first = preds["date"].min()
    days  = pd.to_datetime(df_daily["date"]).dt.normalize()
    out   = days.map(preds.set_index("date")["lookback"])
    if out[days >= first].isna().any():
        raise ValueError(f"{path} has no prediction for some days after {first.date()}. "
                         f"Run svm/walk_forward.py again.")
    return out.fillna(4).astype("int64"), first


def _parse_args():
    ap = argparse.ArgumentParser(description="NIFTY 50 market structure backtest")
    ap.add_argument("--lookback", default="svm",
                    help="'svm' (default) for walk-forward predictions, or a fixed number such as 4")
    return ap.parse_args()


if __name__ == "__main__":
    args = _parse_args()

    # ── Load historical CSV data explicitly ───────────────────────────────────
    # fetch_historical.py reads from:
    #   data/historical_cache/NIFTY_50_60minute.csv
    #   data/historical_cache/NIFTY_50_day.csv
    #
    # Place those files there before running.  The live system (kite_data.py)
    # is never imported here, so this is completely safe to run while
    # live_signals.py is running on the VPS.
    from data.fetch_historical import load_60m, load_daily

    print("Loading historical CSV data...")
    df_60m   = load_60m()
    df_daily = load_daily()

    # Pass data directly into the pipeline — the internal kite fallback
    # inside signal_v2.generate_signals() is bypassed entirely.
    print("\nGenerating signals (v2 pipeline)...")
    if args.lookback == "svm":
        lookbacks, first = load_svm_lookbacks(df_daily)
        signals = generate_signals(df_60m, df_daily, DEFAULT_LOOKBACK=lookbacks)
        signals = signals[signals["date"].dt.normalize() > first].reset_index(drop=True)
        print(f"Walk-forward SVM lookback, trading from {signals['date'].iloc[0].date()}")
    else:
        signals = generate_signals(df_60m, df_daily, DEFAULT_LOOKBACK=int(args.lookback))
        print(f"Fixed lookback {int(args.lookback)}, full history")

    print("\nRunning backtest v3 (dynamic risk sizing)...")
    trades, summary, engine = run_backtest(signals)

    if len(trades) == 0:
        print("No trades generated.")
        sys.exit(1)

    # ── Print summary ─────────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"  BACKTEST v3 — DYNAMIC RISK MANAGEMENT RESULTS")
    print(f"{'='*60}")

    capital_keys = {"total_pnl", "avg_win", "avg_loss",
                    "max_drawdown_abs", "initial_equity", "final_equity"}
    pct_keys     = {"win_rate_pct", "max_drawdown_pct", "cagr_pct"}

    for k, v in summary.items():
        label = k.replace("_", " ").title()
        if k in capital_keys:
            print(f"  {label:<28}: ₹{v:>12,.0f}")
        elif k in pct_keys:
            print(f"  {label:<28}: {v:>8.2f} %")
        else:
            print(f"  {label:<28}: {v}")

    # ── Save outputs ──────────────────────────────────────────────────────────
    trades_path = OUTPUT_DIR / "trades_log_v3.csv"
    trades.to_csv(trades_path, index=False)
    print(f"\nTrade log → {trades_path}")

    chart_path = OUTPUT_DIR / "equity_curve_v3.png"
    plot_results(trades, daily_equity_curve(signals, trades), summary, chart_path)

    # ── Breakdowns ────────────────────────────────────────────────────────────
    print("\nExit reason breakdown:")
    print(trades["exit_reason"].value_counts().to_string())

    print("\nDirection breakdown:")
    print(trades["direction"].value_counts().to_string())

    print("\nPath breakdown:")
    print(trades["path"].value_counts().to_string())

    print("\nYear-by-year:")
    trades["year"] = pd.to_datetime(trades["entry_date"]).dt.year
    by_year = trades.groupby("year").agg(
        n=("pnl_rupees",     "count"),
        pnl=("pnl_rupees",   "sum"),
        wins=("win",          "sum"),
        avg_lots=("lots",     "mean"),
        start_eq=("equity_before", "first"),
        end_eq=("equity_after",    "last"),
    ).reset_index()
    by_year["win_rate"] = (by_year.wins / by_year.n * 100).round(1)
    by_year["avg_lots"] = by_year["avg_lots"].round(2)
    print(by_year.to_string())

    print("\nBinding constraint distribution:")
    print(trades["binding_constraint"].value_counts().to_string())

    print("\nRisk engine final state:")
    snap = engine.snapshot()
    for k, v in snap.items():
        print(f"  {k:<22}: {v}")
