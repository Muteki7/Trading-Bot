"""
fetch_historical.py
-------------------
Loads and cleans Kaggle NIFTY 50 CSV data.
Later: swap load_60m() / load_daily() with Zerodha KiteConnect calls
and nothing else in the codebase changes.
"""

import pandas as pd
from pathlib import Path

DATA_DIR = Path(__file__).parent / "historical_cache"

# NSE market hours (IST)
MARKET_OPEN_HOUR  = 9
MARKET_CLOSE_HOUR = 15  # last valid 60M bar starts at 15:15


def _clean(df: pd.DataFrame, freq: str) -> pd.DataFrame:
    """Shared cleaning steps for any timeframe."""
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Drop Muhurat / after-market candles (hour > 15 on 60M)
    if freq == "60min":
        df = df[df["date"].dt.hour <= MARKET_CLOSE_HOUR].copy()

    # Drop volume column — it's all zeros (index data)
    if "volume" in df.columns:
        df = df.drop(columns=["volume"])

    # Sanity: remove any rows with zero or negative prices
    price_cols = ["open", "high", "low", "close"]
    df = df[(df[price_cols] > 0).all(axis=1)].copy()

    df = df.reset_index(drop=True)
    return df


def load_60m() -> pd.DataFrame:
    """
    Returns cleaned 60-minute OHLC DataFrame.
    Columns: date (datetime), open, high, low, close
    """
    path = DATA_DIR / "NIFTY 50_60minute.csv"
    df = pd.read_csv(path)
    df = _clean(df, freq="60min")
    print(f"[60M]  Loaded {len(df):,} candles  "
          f"({df['date'].min().date()} → {df['date'].max().date()})")
    return df


def load_daily() -> pd.DataFrame:
    """
    Returns cleaned daily OHLC DataFrame.
    Columns: date (datetime), open, high, low, close
    """
    path = DATA_DIR / "NIFTY 50_day.csv"
    df = pd.read_csv(path)
    df = _clean(df, freq="daily")
    # Normalise daily dates to date-only (no time component)
    df["date"] = df["date"].dt.normalize()
    print(f"[Daily] Loaded {len(df):,} candles  "
          f"({df['date'].min().date()} → {df['date'].max().date()})")
    return df


def align_daily_to_60m(df_daily: pd.DataFrame,
                        df_60m: pd.DataFrame) -> pd.DataFrame:
    """
    For each 60M candle, attach the daily row for that trading date.
    Returns df_60m with extra columns: d_open, d_high, d_low, d_close.
    Used by Gate 0 and Gate 1 to read daily context while iterating 60M bars.
    """
    daily = df_daily.copy()
    daily["trading_date"] = daily["date"].dt.date
    daily = daily.rename(columns={
        "open": "d_open", "high": "d_high",
        "low": "d_low", "close": "d_close"
    })[["trading_date", "d_open", "d_high", "d_low", "d_close"]]

    out = df_60m.copy()
    out["trading_date"] = out["date"].dt.date
    out = out.merge(daily, on="trading_date", how="left")
    return out


if __name__ == "__main__":
    df60  = load_60m()
    dfd   = load_daily()
    print("\nSample 60M:")
    print(df60.head(3).to_string())
    print("\nSample Daily:")
    print(dfd.head(3).to_string())
