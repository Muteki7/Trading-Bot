"""
You need to extract exactly these four functions verbatim from your notebook into this file — no logic changes

compute_kama() — from cell id: 48540b9e

build_candidate_moments() — from cell id: fc0632c9 (the df_feat builder)

fit_heuristic_thresholds() — from cell id: a6ace88a

apply_heuristic_label() — from cell id: a6ace88a

make_xy() — from cell id: a6dfe21a

These functions are pure computations with no training dependency, so they're safe to run live.
"""

from __future__ import annotations
import numpy as np
import pandas as pd
from scipy.stats import skew, kurtosis
from statsmodels.tsa.stattools import adfuller

EPS = 1e-12

WINDOW_GRID = {
    "mean_w":   [3, 5, 10, 20],
    "logvar_w": [5, 10, 20, 40],
    "skew_w":   [10, 20, 40],
    "kurt_w":   [20, 40, 60],
}
all_windows = sorted({w for vals in WINDOW_GRID.values() for w in vals})


def normalize_cfg(cfg):
    cfg = dict(cfg)
    int_keys   = ["mean_w", "logvar_w", "skew_w", "kurt_w"]
    float_keys = ["var_q", "kurt_q", "mean_q"]
    for k in int_keys:
        cfg[k] = int(round(cfg[k]))
    for k in float_keys:
        cfg[k] = float(cfg[k])
    return cfg


def cfg_feature_cols(cfg):
    cfg = normalize_cfg(cfg)
    return [
        f"kama_mean_{cfg['mean_w']}",
        f"kama_logvar_{cfg['logvar_w']}",
        f"kama_skew_{cfg['skew_w']}",
        f"kama_kurt_{cfg['kurt_w']}",
    ]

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

    return min_d, scan_df  # ← THIS WAS MISSING


def build_candidate_moments(df, ret_col="kama_ret", windows=all_windows):
    out = df.copy()
    for w in windows:
        r = out[ret_col].rolling(w)
        out[f"kama_mean_{w}"] = r.mean()
        out[f"kama_logvar_{w}"] = np.log(r.var() + EPS)
        out[f"kama_skew_{w}"] = r.apply(lambda x: skew(x, bias=False), raw=False)
        out[f"kama_kurt_{w}"] = r.apply(lambda x: kurtosis(x, fisher=True, bias=False), raw=False)
    return out

def fit_heuristic_thresholds(train_df, cfg):
    mean_col, var_col, skew_col, kurt_col = cfg_feature_cols(cfg)
    return {
        "mean_thresh": train_df[mean_col].quantile(cfg["mean_q"]),
        "var_thresh": train_df[var_col].quantile(cfg["var_q"]),
        #"skew_thresh": train_df[skew_col].quantile(cfg["skew_q"]),
        "kurt_thresh": train_df[kurt_col].quantile(cfg["kurt_q"]),
    }

def apply_heuristic_label(df, cfg, thr):
    mean_col, var_col, skew_col, kurt_col = cfg_feature_cols(cfg)

    out = pd.Series("R0_MID", index=df.index, dtype=object)
    missing = df[[mean_col, var_col, skew_col, kurt_col]].isna().any(axis=1)
    out.loc[missing] = np.nan

    short_mask = (
        (df[skew_col] < -0.5) &
        (df[kurt_col] > thr["kurt_thresh"]) &
        (df[var_col] > thr["var_thresh"]) &
        (df[mean_col] <= thr["mean_thresh"])
    )

    long_mask = (
        (df[mean_col] > thr["mean_thresh"]) &
        (df[skew_col] > 0.0) &
        (df[kurt_col] <= thr["kurt_thresh"]) &
        (df[var_col] < thr["var_thresh"] + 0.5)
    )

    out.loc[short_mask] = "R1_SHORT"
    out.loc[long_mask] = "R2_LONG"
    return out

def make_xy(train_df, test_df, base_cols, expected_columns=None):
    X_train = train_df[base_cols + ["heuristic_regime_label"]].copy()
    X_test = test_df[base_cols + ["heuristic_regime_label"]].copy()

    X_train = pd.get_dummies(X_train, columns=["heuristic_regime_label"], dummy_na=False)
    X_test = pd.get_dummies(X_test, columns=["heuristic_regime_label"], dummy_na=False)

    X_train, X_test = X_train.align(X_test, join="outer", axis=1, fill_value=0)

    if expected_columns is not None:
        X_test = X_test.reindex(columns=expected_columns, fill_value=0)

    return X_train, X_test