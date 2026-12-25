"""
risk_engine.py  –  Sharpe / Calmar-Based Dynamic Risk Management
=================================================================
Integrates with the Gate0–Gate2 signal pipeline to produce a
per-trade risk fraction `q` that adapts to:

  1. Realised return volatility (volatility targeting)
  2. Rolling Sharpe ratio  (reward-per-unit-risk quality)
  3. Current drawdown      (linear de-risk as losses deepen)
  4. Rolling Calmar ratio  (annualised-return / max-drawdown quality)

Combined fraction:
    q = q_base · m_Sharpe · m_DD · m_Calmar

Lot size for the next trade:
    lots = floor( q · equity / (risk_pts · LOT_SIZE) )
    lots is clamped to [MIN_LOTS, MAX_LOTS]

Usage (inside run_backtest):
    engine = RiskEngine(initial_equity=INITIAL_EQUITY, **cfg)
    ...
    # when a trade is closed:
    engine.update_after_trade(pnl_rupees)
    # before opening the next trade:
    q   = engine.risk_fraction_for_next_trade()
    lots = engine.lots_for_signal(risk_pts, LOT_SIZE)
"""

from __future__ import annotations
import math
import numpy as np
from dataclasses import dataclass, field
from typing import List


# ── Default configuration ─────────────────────────────────────────────────────

@dataclass
class RiskConfig:
    # Rolling window (number of trades)
    window_trades: int   = 30

    # Baseline risk fraction of equity per trade (used before history fills)
    q0: float            = 0.01         # 1 % of equity

    # Volatility targeting
    sigma_target: float  = 0.20         # 20 % annualised target vol
    trades_per_year: int = 60           # approximate trades/year

    # Sharpe multiplier
    s_ref: float         = 1.0          # reference (acceptable) Sharpe
    alpha_s: float       = 0.5          # sensitivity
    m_s_min: float       = 0.25
    m_s_max: float       = 2.0

    # Drawdown multiplier  (fractions, not percent)
    d1: float            = 0.10         # early-warning threshold (10 %)
    d_max: float         = 0.25         # hard ceiling (25 %)
    m_dd_min: float      = 0.0          # 0 = halt trading at d_max

    # Calmar multiplier
    c_ref: float         = 1.0          # reference Calmar
    m_c_min: float       = 0.25
    m_c_max: float       = 2.0

    # ── Dynamic lot sizing constraints (replace fixed max_lots) ──────────────
    min_lots: int        = 1           # always take at least 1 lot on a valid signal

    # 1. Volatility floor: risk_pts_eff = max(risk_pts, k * ATR)
    vol_floor_k: float   = 0.75

    # 2. Notional leverage cap: lots_lev = floor(lambda_max * E / (P * LOT_SIZE))
    lambda_max: float    = 5.0

    # 3. Equity-based soft cap: lots_eq_cap = L0 * (E / E0)^gamma
    equity_cap_base_lots: int   = 10
    equity_cap_gamma: float     = 0.5


# ── Risk Engine ───────────────────────────────────────────────────────────────

class RiskEngine:
    """
    Stateful risk engine that must be updated after each closed trade and
    queried before each new entry.
    """

    def __init__(self, initial_equity: float, cfg: RiskConfig | None = None):
        self.cfg = cfg or RiskConfig()
        self.equity: float = initial_equity
        self.peak_equity: float = initial_equity
        self._initial_equity: float = initial_equity   # reference for equity-cap power law

        self._trade_returns: List[float] = []   # R_i = pnl / equity_before
        self._equity_curve:  List[float] = []   # equity after each trade

    # ── Public interface ──────────────────────────────────────────────────────

    def update_after_trade(self, pnl_rupees: float) -> None:
        """Call once when a trade closes.  Updates equity and return history."""
        equity_before = self.equity
        self.equity  += pnl_rupees
        self.peak_equity = max(self.peak_equity, self.equity)

        r_i = pnl_rupees / equity_before if equity_before > 0 else 0.0
        self._trade_returns.append(r_i)
        self._equity_curve.append(self.equity)

    def risk_fraction_for_next_trade(self) -> float:
        """
        Returns the combined risk fraction q ∈ [0, 1] for the next trade.
        Falls back to q0 until the window is full.
        """
        cfg = self.cfg
        w   = cfg.window_trades
        n   = len(self._trade_returns)

        # ── Not enough history: conservative flat risk ────────────────────────
        if n < max(5, w // 3):
            return cfg.q0

        window = self._trade_returns[-w:]   # last W returns (or fewer)

        # ── 1. Volatility targeting → q_base ─────────────────────────────────
        q_base = self._vol_targeted_risk(window)

        # ── 2. Sharpe multiplier ──────────────────────────────────────────────
        m_s = self._sharpe_multiplier(window)

        # ── 3. Drawdown multiplier ────────────────────────────────────────────
        m_dd = self._drawdown_multiplier()

        # ── 4. Calmar multiplier ──────────────────────────────────────────────
        m_c = self._calmar_multiplier(window)

        q = q_base * m_s * m_dd * m_c
        q = max(0.0, min(q, 0.20))          # hard cap at 20 % of equity
        return q

    def lots_for_signal(self,
                        risk_pts:    float,
                        lot_size:    float,
                        entry_price: float,
                        atr:         float) -> tuple[int, dict]:
        """
        Compute the lot count for the next trade using three simultaneous constraints.

        Parameters
        ----------
        risk_pts    : abs(entry_price - sl_level) from Gate2 (points)
        lot_size    : points-to-rupees multiplier  (e.g. 65 for NIFTY futures)
        entry_price : close price at signal bar    (used for notional leverage cap)
        atr         : 14-period ATR on the signal bar (60M)

        Returns
        -------
        lots        : final lot count (int)
        breakdown   : dict with each constraint's lot count for logging
        """
        cfg = self.cfg
        E   = self.equity
        E0  = self._initial_equity

        #Guard if equity is wiped out, take no new positions
        if E <= 0:
            return cfg.min_lots, {}

        if risk_pts is None or risk_pts <= 0 or lot_size <= 0 or entry_price <= 0:
            return cfg.min_lots, {}

        q = self.risk_fraction_for_next_trade()

        # ── 1. Volatility-floored risk sizing ─────────────────────────────────
        atr_eff         = atr if (atr is not None and atr > 0) else risk_pts
        risk_pts_eff    = max(risk_pts, cfg.vol_floor_k * atr_eff)
        risk_per_lot    = risk_pts_eff * lot_size
        lots_risk       = int(math.floor(q * E / risk_per_lot)) if risk_per_lot > 0 else 1

        # ── 2. Notional leverage cap ──────────────────────────────────────────
        notional_per_lot = entry_price * lot_size
        lots_leverage    = int(math.floor(cfg.lambda_max * E / notional_per_lot)) \
                           if notional_per_lot > 0 else lots_risk

        # ── 3. Equity-based soft cap (power-law) ──────────────────────────────
        growth_ratio = max(0.0, E / E0 if E0 > 0 else 1.0) #Clamping growth rate to floor of zero so we don't blow up math.floor()
        lots_eq_cap      = cfg.equity_cap_base_lots * (growth_ratio ** cfg.equity_cap_gamma)

        # ── Combine ───────────────────────────────────────────────────────────
        lots = max(cfg.min_lots,
                   min(lots_risk, lots_leverage, int(math.floor(lots_eq_cap))))

        breakdown = {
            "q":                round(q, 5),
            "risk_pts_raw":     round(risk_pts, 2),
            "risk_pts_eff":     round(risk_pts_eff, 2),
            "atr":              round(atr_eff, 2),
            "lots_risk":        lots_risk,
            "lots_leverage":    lots_leverage,
            "lots_eq_cap":      round(lots_eq_cap, 2),
            "binding":          (
                "risk"     if lots == lots_risk     and lots < lots_leverage else
                "leverage" if lots == lots_leverage and lots < lots_risk     else
                "eq_cap"   if lots == int(math.floor(lots_eq_cap))           else
                "min"
            ),
        }
        return lots, breakdown

    # ── Diagnostic snapshot ───────────────────────────────────────────────────

    def snapshot(self) -> dict:
        """Returns current engine state for logging / debugging."""
        cfg = self.cfg
        w   = cfg.window_trades
        n   = len(self._trade_returns)
        window = self._trade_returns[-w:] if n >= 1 else []

        cur_dd = self._current_drawdown_fraction()
        sharpe = self._rolling_sharpe(window) if window else None
        calmar = self._rolling_calmar(window) if window else None

        E   = self.equity
        E0  = self._initial_equity
        growth      = max(0.0, E / E0 if E0 > 0 else 1.0)   # equity can go below zero
        lots_eq_cap = cfg.equity_cap_base_lots * (growth ** cfg.equity_cap_gamma)

        return {
            "equity":           round(E, 0),
            "peak_equity":      round(self.peak_equity, 0),
            "current_dd_pct":   round(cur_dd * 100, 2),
            "trades_logged":    n,
            "rolling_sharpe":   round(sharpe, 3) if sharpe is not None else None,
            "rolling_calmar":   round(calmar, 3) if calmar is not None else None,
            "q":                round(self.risk_fraction_for_next_trade(), 5),
            "m_sharpe":         round(self._sharpe_multiplier(window), 3) if window else 1.0,
            "m_dd":             round(self._drawdown_multiplier(), 3),
            "m_calmar":         round(self._calmar_multiplier(window), 3) if window else 1.0,
            "lots_eq_cap_now":  round(lots_eq_cap, 2),
            "lambda_max":       cfg.lambda_max,
            "vol_floor_k":      cfg.vol_floor_k,
        }

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _vol_targeted_risk(self, window: list) -> float:
        """q_base = q0 * (sigma_target / sigma_hat)  capped at 3×q0."""
        cfg = self.cfg
        if len(window) < 2:
            return cfg.q0
        sigma_hat = float(np.std(window, ddof=1))
        if sigma_hat < 1e-10:
            return cfg.q0
        # per-trade sigma → annualised: sigma_hat * sqrt(N_yr)
        sigma_hat_ann = sigma_hat * math.sqrt(cfg.trades_per_year)
        q_base = cfg.q0 * (cfg.sigma_target / sigma_hat_ann)
        return max(cfg.q0 * 0.25, min(cfg.q0 * 4.0, q_base))

    def _rolling_sharpe(self, window: list) -> float:
        if len(window) < 2:
            return 0.0
        arr = np.array(window)
        mu  = arr.mean()
        sig = arr.std(ddof=1)
        if sig < 1e-10:
            return 0.0
        return float(mu / sig)

    def _sharpe_multiplier(self, window: list) -> float:
        cfg = self.cfg
        s_w = self._rolling_sharpe(window)
        m   = 1.0 + cfg.alpha_s * (s_w - cfg.s_ref)
        return max(cfg.m_s_min, min(cfg.m_s_max, m))

    def _current_drawdown_fraction(self) -> float:
        if self.peak_equity <= 0:
            return 0.0
        return max(0.0, 1.0 - self.equity / self.peak_equity)

    def _drawdown_multiplier(self) -> float:
        cfg    = self.cfg
        dd_cur = self._current_drawdown_fraction()
        if dd_cur <= cfg.d1:
            return 1.0
        if dd_cur >= cfg.d_max:
            return cfg.m_dd_min
        # Piecewise linear between d1 and d_max
        frac = (dd_cur - cfg.d1) / (cfg.d_max - cfg.d1)
        return 1.0 - (1.0 - cfg.m_dd_min) * frac

    def _rolling_calmar(self, window: list) -> float:
        cfg = self.cfg
        if len(window) < 2:
            return 0.0
        arr    = np.array(window)
        mu     = float(arr.mean())
        # Annualised return
        ann_ret = (1.0 + mu) ** cfg.trades_per_year - 1.0
        # Max drawdown within window using equity curve slice
        w       = len(window)
        eq_slice = self._equity_curve[-w:]
        if len(eq_slice) < 2:
            return 0.0
        eq_arr   = np.array(eq_slice)
        peaks    = np.maximum.accumulate(eq_arr)
        dds      = np.where(peaks > 0, 1.0 - eq_arr / peaks, 0.0)
        max_dd_w = float(dds.max())
        if max_dd_w < 1e-6:
            return cfg.c_ref   # no drawdown → treat as good
        return ann_ret / max_dd_w

    def _calmar_multiplier(self, window: list) -> float:
        cfg  = self.cfg
        c_w  = self._rolling_calmar(window)
        # Clip Calmar to reasonable range before capping multiplier
        c_w  = max(-5.0, min(10.0, c_w))
        m    = c_w / cfg.c_ref
        return max(cfg.m_c_min, min(cfg.m_c_max, m))
