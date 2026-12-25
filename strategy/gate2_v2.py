"""
gate2.py - LTF Entry Trigger (v2 + Path C: IMPULSE)
=====================================================
Path A  TRENDING  : Classic LL-LH-LL / HH-HL-HH swing structure
Path B  BREAKOUT  : Daily consolidation zone breakout
Path C  IMPULSE   : Single abnormally-large 60M bar that breaks a fresh
                    Donchian band in the direction of HTF bias.
                    Designed to capture fast momentum moves (e.g. news,
                    macro events) that the swing-structure paths miss
                    because they require multiple bars to confirm.

Priority order per bar:  A → B → C
"""
import pandas as pd
import numpy as np

SWING_LOOKBACK        = 3
MIN_DAILY_CONSOL_DAYS = 5
MAX_DAILY_CONSOL_DAYS = 30
CONSOL_RANGE_PCT      = 3.0
EQUAL_PRICE_TOL       = 0.003

# ── Path C: IMPULSE parameters ────────────────────────────────────────────────
IMPULSE_ATR_MULT   = 1.8    # bar's true range must be >= k1 * ATR_14
IMPULSE_CLOSE_FRAC = 0.25   # close in bottom/top X% of bar range
IMPULSE_DON_N      = 14     # Donchian lookback (bars, exclusive of current bar)
IMPULSE_MIN_INSIDE = 2      # min prior bars closed inside band (freshness filter)


def _swing_highs_idx(highs: np.ndarray, lookback: int) -> list:
    n, out = len(highs), []
    for i in range(lookback, n - lookback):
        window = highs[i - lookback: i + lookback + 1]
        if highs[i] == window.max() and list(window).count(highs[i]) == 1:
            out.append(i)
    return out


def _swing_lows_idx(lows: np.ndarray, lookback: int) -> list:
    n, out = len(lows), []
    for i in range(lookback, n - lookback):
        window = lows[i - lookback: i + lookback + 1]
        if lows[i] == window.min() and list(window).count(lows[i]) == 1:
            out.append(i)
    return out


# ── Path A: Trending ──────────────────────────────────────────────────────────
# A swing at bar x is only confirmed once SWING_LOOKBACK more bars have closed,
# so bar i may use it only when x + SWING_LOOKBACK <= i.

def _check_trending_short(highs, lows, closes, i, sh_idx, sl_idx):
    past_sl = [x for x in sl_idx if x + SWING_LOOKBACK <= i]
    past_sh = [x for x in sh_idx if x + SWING_LOOKBACK <= i]
    if len(past_sl) < 2 or len(past_sh) < 1:
        return None
    ll_idx = past_sl[-1]
    lh_idx = past_sh[-1]
    if lh_idx <= ll_idx:
        return None
    if lows[ll_idx] >= lows[past_sl[-2]]:
        return None
    if closes[i] >= lows[ll_idx]:
        return None
    return {"signal": "SHORT", "path": "TRENDING",
            "entry_price": closes[i], "sl_level": highs[lh_idx]}


def _check_trending_long(highs, lows, closes, i, sh_idx, sl_idx):
    past_sh = [x for x in sh_idx if x + SWING_LOOKBACK <= i]
    past_sl = [x for x in sl_idx if x + SWING_LOOKBACK <= i]
    if len(past_sh) < 2 or len(past_sl) < 1:
        return None
    hh_idx = past_sh[-1]
    hl_idx = past_sl[-1]
    if hl_idx <= hh_idx:
        return None
    if highs[hh_idx] <= highs[past_sh[-2]]:
        return None
    if closes[i] <= highs[hh_idx]:
        return None
    return {"signal": "LONG", "path": "TRENDING",
            "entry_price": closes[i], "sl_level": lows[hl_idx]}


# ── Path B: Daily consolidation breakout ──────────────────────────────────────

def build_daily_consolidation_zones(df_daily: pd.DataFrame) -> list:
    df     = df_daily.copy().reset_index(drop=True)
    highs  = df["high"].values
    lows   = df["low"].values
    dates  = df["date"].values
    zones  = []

    for end in range(MIN_DAILY_CONSOL_DAYS, len(df)):
        for start in range(max(0, end - MAX_DAILY_CONSOL_DAYS),
                           end - MIN_DAILY_CONSOL_DAYS + 1):
            wh = highs[start:end]
            wl = lows[start:end]
            rh = wh.max()
            rl = wl.min()
            rng_pct = (rh - rl) / rl * 100
            if rng_pct > CONSOL_RANGE_PCT:
                break
            n_days = end - start
            if n_days < MIN_DAILY_CONSOL_DAYS:
                continue
            mid = len(wh) // 2

            low_touches = np.sum(np.abs(wl - rl) / rl < EQUAL_PRICE_TOL)
            if low_touches >= 2 and mid > 0:
                early_h = wh[:mid].max()
                late_h  = wh[mid:].max()
                if late_h < early_h * (1 - EQUAL_PRICE_TOL):
                    zones.append({"start_date": pd.Timestamp(dates[start]).date(),
                                  "end_date":   pd.Timestamp(dates[end - 1]).date(),
                                  "range_low":  rl, "range_high": rh, "direction": "SHORT"})

            high_touches = np.sum(np.abs(wh - rh) / rh < EQUAL_PRICE_TOL)
            if high_touches >= 2 and mid > 0:
                early_l = wl[:mid].min()
                late_l  = wl[mid:].min()
                if late_l > early_l * (1 + EQUAL_PRICE_TOL):
                    zones.append({"start_date": pd.Timestamp(dates[start]).date(),
                                  "end_date":   pd.Timestamp(dates[end - 1]).date(),
                                  "range_low":  rl, "range_high": rh, "direction": "LONG"})

    deduped = {}
    for z in zones:
        key = (z["end_date"], z["direction"])
        if key not in deduped or (
            (z["end_date"] - z["start_date"]) >
            (deduped[key]["end_date"] - deduped[key]["start_date"])
        ):
            deduped[key] = z
    return list(deduped.values())


def _get_active_zone(zones: list, trading_date, direction: str):
    candidates = [z for z in zones if z["direction"] == direction
                  and z["end_date"] < trading_date
                  and (trading_date - z["end_date"]).days <= 5]
    return max(candidates, key=lambda z: z["end_date"]) if candidates else None


def _check_breakout_short(opens, closes, i, trading_date, zones):
    zone = _get_active_zone(zones, trading_date, "SHORT")
    if zone is None:
        return None
    body_low = min(opens[i], closes[i])
    if body_low >= zone["range_low"] or closes[i] >= zone["range_low"]:
        return None
    return {"signal": "SHORT", "path": "BREAKOUT",
            "entry_price": closes[i], "sl_level": zone["range_high"]}


def _check_breakout_long(opens, closes, i, trading_date, zones):
    zone = _get_active_zone(zones, trading_date, "LONG")
    if zone is None:
        return None
    body_high = max(opens[i], closes[i])
    if body_high <= zone["range_high"] or closes[i] <= zone["range_high"]:
        return None
    return {"signal": "LONG", "path": "BREAKOUT",
            "entry_price": closes[i], "sl_level": zone["range_low"]}


# ── Path C: IMPULSE ───────────────────────────────────────────────────────────

def _check_impulse_short(highs, lows, closes, atrs, i,
                          k1=IMPULSE_ATR_MULT,
                          c_max=IMPULSE_CLOSE_FRAC,
                          don_n=IMPULSE_DON_N,
                          min_inside=IMPULSE_MIN_INSIDE):
    """
    Bearish impulse: one large, directional 60M bar that freshly breaks
    the prior don_n-bar Donchian low while HTF bias is BEARISH.

    Checks:
      A  tr >= k1 * ATR_14          (abnormally large bar)
      B  close in bottom c_max of range  (strong close, not a doji/wick)
      C  low[i] < min(low[i-don_n:i])   (fresh structure break)
      D  >= min_inside prior closes above don_low  (not mid-waterfall)

    Entry = close[i],  SL = high[i]
    """
    if atrs is None or i < don_n:
        return None
    atr = atrs[i]
    if atr <= 0:
        return None

    tr = highs[i] - lows[i]
    if tr <= 0:
        return None

    # A: large bar
    if tr < k1 * atr:
        return None

    # B: bearish close (bottom fraction of bar)
    if (closes[i] - lows[i]) / tr > c_max:
        return None

    # C: fresh Donchian break
    don_low = float(np.min(lows[i - don_n: i]))
    if lows[i] >= don_low:
        return None

    # D: freshness — enough prior bars still closed above the band
    bars_inside = int(np.sum(closes[i - don_n: i] > don_low))
    if bars_inside < min_inside:
        return None

    return {"signal": "SHORT", "path": "IMPULSE",
            "entry_price": closes[i], "sl_level": highs[i]}


def _check_impulse_long(highs, lows, closes, atrs, i,
                         k1=IMPULSE_ATR_MULT,
                         c_max=IMPULSE_CLOSE_FRAC,
                         don_n=IMPULSE_DON_N,
                         min_inside=IMPULSE_MIN_INSIDE):
    """
    Bullish impulse: mirror of the short version.

    Checks:
      A  tr >= k1 * ATR_14
      B  close in top c_max of range
      C  high[i] > max(high[i-don_n:i])
      D  >= min_inside prior closes below don_high

    Entry = close[i],  SL = low[i]
    """
    if atrs is None or i < don_n:
        return None
    atr = atrs[i]
    if atr <= 0:
        return None

    tr = highs[i] - lows[i]
    if tr <= 0:
        return None

    # A: large bar
    if tr < k1 * atr:
        return None

    # B: bullish close (top fraction of bar)
    if (closes[i] - lows[i]) / tr < (1.0 - c_max):
        return None

    # C: fresh Donchian breakout (to the upside)
    don_high = float(np.max(highs[i - don_n: i]))
    if highs[i] <= don_high:
        return None

    # D: freshness — enough prior bars still closed below the band
    bars_inside = int(np.sum(closes[i - don_n: i] < don_high))
    if bars_inside < min_inside:
        return None

    return {"signal": "LONG", "path": "IMPULSE",
            "entry_price": closes[i], "sl_level": lows[i]}


# ── Main Gate 2 ───────────────────────────────────────────────────────────────

def compute_gate2_signals(df_60m: pd.DataFrame,
                           gate1_series: pd.Series,
                           date_to_gate1: dict,
                           daily_zones: list,
                           atr_arr: np.ndarray = None) -> pd.DataFrame:
    """
    atr_arr : pre-computed 14-period ATR aligned to df_60m rows.
              Pass None to disable Path C (impulse) detection.
    """
    df = df_60m.copy().reset_index(drop=True)
    df["trading_date"] = df["date"].dt.date
    df["gate1_bias"]   = df["trading_date"].map(date_to_gate1).fillna("NO_BIAS")

    opens  = df["open"].values
    highs  = df["high"].values
    lows   = df["low"].values
    closes = df["close"].values
    dates  = df["trading_date"].values

    sh_all = _swing_highs_idx(highs, SWING_LOOKBACK)
    sl_all = _swing_lows_idx(lows,   SWING_LOOKBACK)

    signals, paths, entries, sl_levels = [], [], [], []

    for i in range(len(df)):
        bias = df.loc[i, "gate1_bias"]

        if bias == "BEARISH":
            result = _check_trending_short(highs, lows, closes, i, sh_all, sl_all)
            if result is None:
                result = _check_breakout_short(opens, closes, i, dates[i], daily_zones)
            if result is None:
                result = _check_impulse_short(highs, lows, closes, atr_arr, i)

        elif bias == "BULLISH":
            result = _check_trending_long(highs, lows, closes, i, sh_all, sl_all)
            if result is None:
                result = _check_breakout_long(opens, closes, i, dates[i], daily_zones)
            if result is None:
                result = _check_impulse_long(highs, lows, closes, atr_arr, i)
        else:
            result = None

        if result:
            signals.append(result["signal"])
            paths.append(result["path"])
            entries.append(result["entry_price"])
            sl_levels.append(result["sl_level"])
        else:
            signals.append("NONE")
            paths.append(None)
            entries.append(None)
            sl_levels.append(None)

    df["signal"]      = signals
    df["path"]        = paths
    df["entry_price"] = entries
    df["sl_level"]    = sl_levels
    return df
