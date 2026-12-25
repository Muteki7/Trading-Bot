# NIFTY 50 market structure trading, with a dynamic lookback

This project tests two ideas on the NIFTY 50 index:

1. Does trading on **market structure** (higher highs and higher lows, or lower highs and lower lows) do better than buying and holding?
2. Does it help to let a **classifier** change how sensitive the strategy is to new swings as the market changes?

**The short answer: not on this data.** With realistic fills and costs, and a model that never sees the future, the classifier did no better than guessing. The strategy had a worse risk-adjusted return than buy and hold.

This is a research project, not a trading product or financial advice.

## Results

13 November 2018 to 22 January 2026, starting with ₹150,000 and trading one lot of 65. Strategy rows are after slippage and estimated futures charges.

| Run | Trades | Profit factor | Annual return | Max drawdown | Sharpe |
|---|---|---|---|---|---|
| **SVM lookback** | 109 | 1.24 | 10.3% | 40.4% | 0.46 |
| Fixed lookback 2 | 106 | 1.45 | 14.8% | 39.2% | 0.57 |
| Fixed lookback 4 | 119 | 1.47 | 16.1% | 30.4% | 0.64 |
| Fixed lookback 8 | 114 | 0.87 | -14.5% | 87.9% | 0.02 |
| Buy and hold NIFTY 50, no dividends | – | – | 13.1% | 38.2% | **0.81** |

![Account value for the SVM lookback, fixed lookbacks and buy and hold](results/svm_comparison.png)

- **The SVM shows no skill.** Its balanced accuracy is 0.302, where guessing scores 0.333.
- **Its timing is no better than luck.** Moving its choices to the wrong dates gave a higher return in 74% of 200 tries.
- **Fixed lookbacks 2 and 4 returned more than buy and hold, but with leverage.** One lot is worth several times the account, and every version of the strategy has a lower Sharpe.
- **2020 made the difference.** The SVM version gained about 133% that year. From 2021 onwards it lost about 6%, while buy and hold gained about 81%.

Returns for each year are in [results/svm_by_year.csv](results/svm_by_year.csv).

## How the strategy works

```mermaid
flowchart LR
    D[Daily bars] --> S["SVM picks a lookback<br/>2, 4 or 8"]
    D --> G0["Gate 0<br/>market state"]
    S --> G0
    G0 --> G1["Gate 1<br/>long, short or no trade"]
    G1 --> G2["Gate 2<br/>entry trigger"]
    H[60-minute bars] --> G2
    G2 --> T[Trade]
```

**The lookback** is the number of bars needed on each side of a high or low before it counts as a swing. A small lookback reacts faster; a large one filters out noise.

| Step | What it does |
|---|---|
| **Gate 0** | Reads the daily swings and decides whether the market is trending, showing signs of a reversal, correcting or ranging |
| **Gate 1** | Allows longs only in a confirmed uptrend and shorts only in a confirmed downtrend |
| **Gate 2** | Looks for an entry on 60-minute bars: a break of the last swing, a breakout from a daily range, or one unusually large bar |

A trade closes when the first of these happens:

1. Price hits the stop, which trails behind 60-minute swings.
2. Gate 0 turns to a correction or a range.
3. The trade has been open for 200 bars, about 29 trading days.

## How the SVM is trained

- **Labels:** each day is labelled with the lookback that did best over the next 120 trading days.
- **Inputs:** four measures of a smoothed price series, plus recent volatility compared with the past year.
- **Walk-forward training:** a new model is trained every quarter, using only labels whose 120 days had already ended. That gives 29 models.
- **Switching:** a new lookback applies from the next trading day, and only to new trades. An open trade keeps the lookback it started with.

The settings were fixed before the first full run and were not changed after seeing the results.

## What makes the backtest realistic

- A swing is used only once enough later bars have confirmed it.
- Intraday trades use the previous day's market state, never the current day's.
- Trades open at the next bar's open, not at the price that triggered the signal.
- If the market opens past the stop, the trade closes at that open, not at the stop price.
- Every fill loses 2 points to slippage. Brokerage, taxes and exchange charges are estimated for each trade.
- Drawdown and Sharpe use daily account values, including open trades.

## Run it

Tested with Python 3.13.

```text
pip install numpy pandas scipy scikit-learn statsmodels matplotlib joblib pytest
```

The predictions are included, so the backtest runs straight away:

```text
python run_backtest_v3.py                 # SVM lookback, from November 2018
python run_backtest_v3.py --lookback 4    # fixed lookback, from January 2015
```

To rebuild everything from the price data:

```text
python svm/make_labels.py
python svm/walk_forward.py
python svm/compare.py
```

No GPU is needed. The published results used scikit-learn 1.8.0; other versions may differ slightly.

To run the tests:

```text
python -m pytest tests
```

**Known failures:** 7 older tests in `test_gate0.py` and `test_gate2.py` fail. They have failed since the first commit and still need to be repaired. The tests for future data, fills, costs and the SVM pass.

## Project layout

| Path | Contents |
|---|---|
| `run_backtest_v3.py` | The backtest |
| `strategy/` | The gates, trailing stop, position sizing and SVM inputs |
| `svm/` | Labels, walk-forward training and the comparison |
| `data/` | Price history, saved labels and predictions |
| `results/` | Comparison tables and chart |
| `tests/` | Tests, including checks that no future data is used |
| `Monte_carlo.py`, `mc_output/` | Resampled trades, to estimate the range of drawdowns |
| `live/`, `replay_signals.py` | Signal alerts and replay using Zerodha Kite Connect. Fixed lookback 4, and no orders are placed. |
| `labeling/` | An unfinished labelling idea, not used |
| `SVM.ipynb` | The original research, kept as a record. The scripts in `svm/` replace it. |

`live/` and `replay_signals.py` also need the `kiteconnect` and `requests` packages, and your own API keys as environment variables.

## Limitations

- **Little data for the classifier.** The full history holds only about 21 separate 120-day periods, each with around 7 or 8 trades.
- **Some hindsight remains.** The lookbacks and entry rules were chosen by someone who had already seen this history.
- **Spot prices stand in for futures.** Futures premiums and rollover costs are not included.
- **Position sizing has no real effect.** The account is small, so the strategy always trades the minimum of one lot.

The price history came from Kaggle.
