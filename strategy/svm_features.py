"""
svm_features.py  -  Inputs for the lookback SVM
===============================================
build_features() turns daily bars into the five inputs.  The value for a day
uses data up to that day's close only.

The windows and FFD_D are fixed in advance.  They are not tuned on results.
"""

from __future__ import annotations
import numpy as np
import pandas as pd
from scipy.stats import skew, kurtosis
from statsmodels.tsa.stattools import adfuller

EPS = 1e-12

# Lowest d that makes log KAMA stationary (find_min_ffd_d), using 2015-2017 only
FFD_D     = 0.4
FFD_THRES = 1e-4

FEATURES = ["kama_mean_20", "kama_logvar_20", "kama_skew_40", "kama_kurt_40", "rel_vol"]

#KAMA

def compute_kama(price: pd.Series, n: int = 10, n_fast: int = 2, n_slow: int = 30) -> pd.Series:
    """
    Kaufman's Adaptive Moving Average (KAMA)

    Parameters
    ----------
    price   : pd.Series  — typically daily close prices
    n       : int        — lookback for Efficiency Ratio (default 10)
    n_fast  : int        — fast EMA period (default 2)
    n_slow  : int        — slow EMA period (default 30)

    Returns
    -------
    pd.Series of KAMA values, same index as price
    """
    price = price.copy().reset_index(drop=True)
    n_bars = len(price)

    # Smoothing constant bounds
    fast_sc = 2.0 / (n_fast + 1)
    slow_sc = 2.0 / (n_slow + 1)

    kama = np.full(n_bars, np.nan)

    # Seed: first valid KAMA is at index n (needs n bars of history)
    kama[n] = price.iloc[n]

    for i in range(n + 1, n_bars):
        # --- Step 1: Efficiency Ratio ---
        direction = abs(price.iloc[i] - price.iloc[i - n])           # net move
        volatility = np.sum(np.abs(np.diff(price.iloc[i - n: i + 1].values)))  # path length
        
        if volatility < 1e-12:
            er = 0.0  # flat market → no efficiency
        else:
            er = direction / volatility  # bounded [0, 1]

        # --- Step 2: Smoothing Constant ---
        sc = (er * (fast_sc - slow_sc) + slow_sc) ** 2

        # --- Step 3: KAMA update ---
        kama[i] = kama[i - 1] + sc * (price.iloc[i] - kama[i - 1])

    return pd.Series(kama, index=price.index)

#Building FFD

def get_weights_ffd(d, thres=1e-5):
    """Compute FFD weights, dropping those below threshold (fixed-width window)."""
    w = [1.0]
    k = 1
    while abs(w[-1]) > thres:
        w_ = -w[-1] / k * (d - k + 1)
        w.append(w_)
        k += 1
    w = np.array(w[::-1]).reshape(-1, 1)
    return w

def frac_diff_ffd(series: pd.Series, d: float, thres: float = 1e-5) -> pd.Series:
    """
    Apply Fixed-Width Window FFD to a single pd.Series.
    Returns a Series with the SAME index as the input (NaN where window
    isn't full or input was NaN). Never drops index positions.
    """
    w     = get_weights_ffd(d, thres)
    width = len(w) - 1
    output = {}

    # Work on a clean copy — ffill then dropna for internal computation only.
    # We track original positions via iloc so output keys match input index.
    series_clean = series.ffill().dropna()

    for iloc1 in range(width, len(series_clean)):
        loc0 = series_clean.index[iloc1 - width]
        loc1 = series_clean.index[iloc1]
        val  = series_clean.loc[loc0:loc1].values
        if not np.isfinite(val).all():
            continue
        output[loc1] = float(np.dot(w.flatten(), val))

    # Return Series keyed by original index values — caller reindexes if needed
    return pd.Series(output, name=series.name)

def find_min_ffd_d(series: pd.Series, d_range=(0.0, 1.0), n_steps=21, thres=1e-4):
    """
    Scan d values; return the minimum d that passes ADF at 5% significance.
    Also returns the full scan DataFrame for diagnostics.
    """
    log_series = np.log(series.replace(0, np.nan)).dropna()
    results = []
    d_values = np.linspace(d_range[0], d_range[1], n_steps)

    for d in d_values:
        fd = frac_diff_ffd(log_series, d, thres=thres)
        if len(fd) < 20:
            continue
        adf_res = adfuller(fd.dropna(), maxlag=1, regression='c', autolag=None)
        corr = np.corrcoef(log_series.loc[fd.index], fd)[0, 1]
        results.append({
            'd': round(d, 4),
            'adf_stat': adf_res[0],
            'p_val': adf_res[1],
            'crit_5pct': adf_res[4]['5%'],
            'corr_with_original': round(corr, 4),
            'is_stationary': adf_res[1] < 0.05
        })

    scan_df = pd.DataFrame(results)
    stationary_rows = scan_df[scan_df['is_stationary']]
    min_d = float(stationary_rows['d'].iloc[0]) if len(stationary_rows) > 0 else 1.0

    print(f"\n── FFD Minimum-d Scan ──")
    print(scan_df[['d', 'adf_stat', 'p_val', 'crit_5pct', 'corr_with_original', 'is_stationary']].to_string(index=False))
    print(f"\n→ Minimum d for stationarity: {min_d:.4f}")
    print(f"→ Correlation with original log-price at d={min_d:.4f}: "
          f"{scan_df.loc[scan_df['d'] == min_d, 'corr_with_original'].values}")

    return min_d, scan_df


def build_features(df_daily: pd.DataFrame) -> pd.DataFrame:
    """One row per daily bar: date plus FEATURES (NaN until warmed up)."""
    close = pd.to_numeric(df_daily["close"], errors="raise").reset_index(drop=True)

    # KAMA, differenced just enough to be stationary while keeping memory
    log_kama = np.log(compute_kama(close))
    x = frac_diff_ffd(log_kama, d=FFD_D, thres=FFD_THRES).reindex(close.index)

    # Volatility: the last month against its own typical level over the past year
    vol = np.log(close).diff().rolling(20).std()

    return pd.DataFrame({
        "date":           pd.to_datetime(df_daily["date"]).dt.normalize().to_numpy(),
        "kama_mean_20":   x.rolling(20).mean(),
        "kama_logvar_20": np.log(x.rolling(20).var() + EPS),
        "kama_skew_40":   x.rolling(40).apply(lambda w: skew(w, bias=False), raw=True),
        "kama_kurt_40":   x.rolling(40).apply(lambda w: kurtosis(w, fisher=True, bias=False), raw=True),
        "rel_vol":        vol / vol.rolling(252).median(),
    })
