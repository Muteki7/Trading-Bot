import os
import math
import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


warnings.filterwarnings("ignore", category=RuntimeWarning)


def max_drawdown_from_equity(equity_curve: np.ndarray) -> tuple[float, np.ndarray]:
    """
    Returns:
        max_dd_pct: scalar in decimal form, e.g. 0.25 for 25%
        dd_series_pct: drawdown series in decimal form
    """
    running_peak = np.maximum.accumulate(equity_curve)
    dd_series = equity_curve / running_peak - 1.0
    max_dd = abs(dd_series.min())
    return max_dd, dd_series


def ecdf(values: np.ndarray):
    x = np.sort(values)
    y = np.arange(1, len(x) + 1) / len(x)
    return x, y


def infer_starting_equity(df: pd.DataFrame, user_start_equity=None) -> float:
    if user_start_equity is not None:
        return float(user_start_equity)

    for col in ["equity_before", "equity_after"]:
        if col in df.columns:
            s = pd.to_numeric(df[col], errors="coerce").dropna()
            if len(s) > 0:
                return float(s.iloc[0])

    return 100000.0  # sensible fallback for INR systems


def build_trade_return_series(df: pd.DataFrame) -> pd.Series:
    """
    Preference order:
    1) trade_return_pct (expected in percent units like 1.5 for 1.5%)
    2) pnl_rupees / equity_before
    3) equity_after / equity_before - 1
    """
    if "trade_return_pct" in df.columns:
        r = pd.to_numeric(df["trade_return_pct"], errors="coerce")
        r = r / 100.0
        if r.notna().sum() > 0:
            return r.dropna().reset_index(drop=True)

    if {"pnl_rupees", "equity_before"}.issubset(df.columns):
        pnl = pd.to_numeric(df["pnl_rupees"], errors="coerce")
        eqb = pd.to_numeric(df["equity_before"], errors="coerce")
        r = pnl / eqb.replace(0, np.nan)
        if r.notna().sum() > 0:
            return r.dropna().reset_index(drop=True)

    if {"equity_before", "equity_after"}.issubset(df.columns):
        eqb = pd.to_numeric(df["equity_before"], errors="coerce")
        eqa = pd.to_numeric(df["equity_after"], errors="coerce")
        r = (eqa / eqb.replace(0, np.nan)) - 1.0
        if r.notna().sum() > 0:
            return r.dropna().reset_index(drop=True)

    raise ValueError(
        "Could not infer trade return series. Need one of: "
        "'trade_return_pct', or ('pnl_rupees' and 'equity_before'), "
        "or ('equity_before' and 'equity_after')."
    )


def build_pnl_series(df: pd.DataFrame, trade_returns: pd.Series, start_equity: float) -> pd.Series:
    """
    Preference:
    1) pnl_rupees
    2) derive from trade returns * equity_before
    3) approximate from trade returns * starting_equity
    """
    if "pnl_rupees" in df.columns:
        pnl = pd.to_numeric(df["pnl_rupees"], errors="coerce")
        if pnl.notna().sum() > 0:
            return pnl.dropna().reset_index(drop=True)

    if "equity_before" in df.columns:
        eqb = pd.to_numeric(df["equity_before"], errors="coerce")
        mask = eqb.notna()
        if mask.sum() > 0:
            aligned_r = build_trade_return_series(df)
            min_len = min(len(eqb[mask].reset_index(drop=True)), len(aligned_r))
            return (aligned_r.iloc[:min_len].reset_index(drop=True) *
                    eqb[mask].reset_index(drop=True).iloc[:min_len])

    return trade_returns * start_equity


def monte_carlo_bootstrap(
    trade_returns: np.ndarray,
    n_sims: int,
    start_equity: float,
    seed: int = 42
):
    rng = np.random.default_rng(seed)
    n_trades = len(trade_returns)

    sampled_idx = rng.integers(0, n_trades, size=(n_sims, n_trades))
    sampled_returns = trade_returns[sampled_idx]

    equity_paths = np.empty((n_sims, n_trades + 1), dtype=float)
    equity_paths[:, 0] = start_equity
    equity_paths[:, 1:] = start_equity * np.cumprod(1.0 + sampled_returns, axis=1)

    drawdown_paths = np.empty_like(equity_paths)
    max_dds = np.empty(n_sims, dtype=float)
    final_equity = equity_paths[:, -1]

    for i in range(n_sims):
        mdd, dd_series = max_drawdown_from_equity(equity_paths[i])
        drawdown_paths[i, :] = dd_series
        max_dds[i] = mdd

    return {
        "sampled_returns": sampled_returns,
        "equity_paths": equity_paths,
        "drawdown_paths": drawdown_paths,
        "max_dds": max_dds,
        "final_equity": final_equity,
    }


def summarize_expectancy(pnl_series: np.ndarray, ret_series: np.ndarray):
    wins = pnl_series[pnl_series > 0]
    losses = pnl_series[pnl_series < 0]

    win_rate = np.mean(pnl_series > 0) if len(pnl_series) else np.nan
    loss_rate = np.mean(pnl_series < 0) if len(pnl_series) else np.nan
    avg_win = wins.mean() if len(wins) else 0.0
    avg_loss_abs = abs(losses.mean()) if len(losses) else 0.0

    expectancy_rupees = win_rate * avg_win - loss_rate * avg_loss_abs
    expectancy_alt = pnl_series.mean() if len(pnl_series) else np.nan

    ret_wins = ret_series[ret_series > 0]
    ret_losses = ret_series[ret_series < 0]
    avg_win_ret = ret_wins.mean() if len(ret_wins) else 0.0
    avg_loss_ret_abs = abs(ret_losses.mean()) if len(ret_losses) else 0.0
    expectancy_return = win_rate * avg_win_ret - loss_rate * avg_loss_ret_abs

    return {
        "n_trades": len(pnl_series),
        "win_rate": win_rate,
        "loss_rate": loss_rate,
        "avg_win_rupees": avg_win,
        "avg_loss_rupees_abs": avg_loss_abs,
        "expectancy_rupees": expectancy_rupees,
        "expectancy_rupees_mean_check": expectancy_alt,
        "avg_win_return": avg_win_ret,
        "avg_loss_return_abs": avg_loss_ret_abs,
        "expectancy_return": expectancy_return,
        "payoff_ratio": (avg_win / avg_loss_abs) if avg_loss_abs > 0 else np.nan,
    }


def monte_carlo_expectancy_distributions(sampled_returns: np.ndarray, pnl_reference: np.ndarray):
    """
    Per simulation:
    - expectancy on return series
    - expectancy on rupee pnl series using sampled pnl bootstrap
    """
    n_sims, n_trades = sampled_returns.shape
    ret_expectancies = sampled_returns.mean(axis=1)

    rng = np.random.default_rng(123)
    pnl_idx = rng.integers(0, len(pnl_reference), size=(n_sims, n_trades))
    sampled_pnl = pnl_reference[pnl_idx]
    pnl_expectancies = sampled_pnl.mean(axis=1)

    return ret_expectancies, pnl_expectancies


def percentile_path(paths: np.ndarray, q: float) -> np.ndarray:
    return np.percentile(paths, q=q, axis=0)


def plot_equity_paths(equity_paths, out_path, n_show=200):
    n_sims = equity_paths.shape[0]
    idx = np.linspace(0, n_sims - 1, min(n_show, n_sims), dtype=int)

    median_path = percentile_path(equity_paths, 50)
    p10 = percentile_path(equity_paths, 10)
    p90 = percentile_path(equity_paths, 90)

    plt.figure(figsize=(14, 8))
    for i in idx:
        plt.plot(equity_paths[i], color="gray", alpha=0.2, linewidth=1) #Making my distrubition visible

    plt.plot(p10, linestyle="--", linewidth=1.5, label="10th percentile path")
    plt.plot(p90, linestyle="--", linewidth=1.5, label="90th percentile path")
    plt.plot(median_path, linewidth=3, color="black", label="Median path")

    plt.title("Monte Carlo Equity Paths")
    plt.xlabel("Trade Number")
    plt.ylabel("Equity")
    plt.legend()
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()


def plot_drawdown_paths(drawdown_paths, out_path, n_show=200):
    n_sims = drawdown_paths.shape[0]
    idx = np.linspace(0, n_sims - 1, min(n_show, n_sims), dtype=int)

    median_path = percentile_path(drawdown_paths, 50)
    p10 = percentile_path(drawdown_paths, 10)
    p90 = percentile_path(drawdown_paths, 90)

    plt.figure(figsize=(14, 8))
    for i in idx:
        plt.plot(drawdown_paths[i] * 100, color="gray", alpha=0.08, linewidth=1) #Drawdown in percentage for better interpretability

    plt.plot(p10 * 100, linestyle="--", linewidth=1.5, label="10th percentile path")
    plt.plot(p90 * 100, linestyle="--", linewidth=1.5, label="90th percentile path")
    plt.plot(median_path * 100, linewidth=3, color="black", label="Median path")

    plt.title("Monte Carlo Drawdown Paths")
    plt.xlabel("Trade Number")
    plt.ylabel("Drawdown (%)")
    plt.legend()
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()


def plot_max_drawdown_distribution(max_dds, out_path):
    x, y = ecdf(max_dds * 100)

    plt.figure(figsize=(12, 7))
    plt.plot(x, y, linewidth=2, label="CDF of Max Drawdown")
    for level in [25, 50, 75]:
        prob_exceed = np.mean((max_dds * 100) >= level)
        plt.axvline(level, linestyle="--", alpha=0.7)
        plt.text(level + 0.5, 0.1, f">= {level}%: {prob_exceed:.1%}", rotation=90, va="bottom")

    plt.title("Cumulative Distribution of Maximum Drawdown")
    plt.xlabel("Maximum Drawdown (%)")
    plt.ylabel("Cumulative Probability")
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()


def plot_expectancy_distribution(expectancies, out_path, title, xlab):
    median_val = np.median(expectancies)
    p10 = np.percentile(expectancies, 10)
    p90 = np.percentile(expectancies, 90)

    plt.figure(figsize=(12, 7))
    plt.hist(expectancies, bins=50, alpha=0.75, edgecolor="black")
    plt.axvline(median_val, linewidth=3, color="black", label=f"Median: {median_val:.4f}")
    plt.axvline(p10, linestyle="--", linewidth=1.5, label=f"P10: {p10:.4f}")
    plt.axvline(p90, linestyle="--", linewidth=1.5, label=f"P90: {p90:.4f}")

    plt.title(title)
    plt.xlabel(xlab)
    plt.ylabel("Frequency")
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()


def save_summary(
    out_csv,
    base_expectancy,
    max_dds,
    final_equity,
    ret_expectancies,
    pnl_expectancies
):
    dd_thresholds = [0.25, 0.50, 0.75]

    rows = [
        ["n_trades", base_expectancy["n_trades"]],
        ["win_rate", base_expectancy["win_rate"]],
        ["loss_rate", base_expectancy["loss_rate"]],
        ["avg_win_rupees", base_expectancy["avg_win_rupees"]],
        ["avg_loss_rupees_abs", base_expectancy["avg_loss_rupees_abs"]],
        ["expectancy_rupees_formula", base_expectancy["expectancy_rupees"]],
        ["expectancy_rupees_mean_check", base_expectancy["expectancy_rupees_mean_check"]],
        ["avg_win_return", base_expectancy["avg_win_return"]],
        ["avg_loss_return_abs", base_expectancy["avg_loss_return_abs"]],
        ["expectancy_return_per_trade", base_expectancy["expectancy_return"]],
        ["payoff_ratio", base_expectancy["payoff_ratio"]],
        ["median_mc_max_drawdown_pct", np.median(max_dds) * 100],
        ["p90_mc_max_drawdown_pct", np.percentile(max_dds, 90) * 100],
        ["p95_mc_max_drawdown_pct", np.percentile(max_dds, 95) * 100],
        ["median_mc_final_equity", np.median(final_equity)],
        ["p10_mc_final_equity", np.percentile(final_equity, 10)],
        ["p90_mc_final_equity", np.percentile(final_equity, 90)],
        ["median_mc_trade_expectancy_return", np.median(ret_expectancies)],
        ["p10_mc_trade_expectancy_return", np.percentile(ret_expectancies, 10)],
        ["p90_mc_trade_expectancy_return", np.percentile(ret_expectancies, 90)],
        ["median_mc_trade_expectancy_rupees", np.median(pnl_expectancies)],
        ["p10_mc_trade_expectancy_rupees", np.percentile(pnl_expectancies, 10)],
        ["p90_mc_trade_expectancy_rupees", np.percentile(pnl_expectancies, 90)],
    ]

    for th in dd_thresholds:
        rows.append([f"prob_max_drawdown_ge_{int(th*100)}pct", np.mean(max_dds >= th)])

    summary_df = pd.DataFrame(rows, columns=["metric", "value"])
    summary_df.to_csv(out_csv, index=False)
    return summary_df


def print_console_report(summary_df: pd.DataFrame):
    lookup = dict(zip(summary_df["metric"], summary_df["value"]))

    print("\n===== MONTE CARLO REPORT =====")
    print(f"Trades: {int(lookup['n_trades'])}")
    print(f"Win rate: {lookup['win_rate']:.2%}")
    print(f"Loss rate: {lookup['loss_rate']:.2%}")
    print(f"Avg win (Rs): {lookup['avg_win_rupees']:.2f}")
    print(f"Avg loss abs (Rs): {lookup['avg_loss_rupees_abs']:.2f}")
    print(f"Trade expectancy (Rs): {lookup['expectancy_rupees_formula']:.2f}")
    print(f"Trade expectancy (% return/trade): {lookup['expectancy_return_per_trade']:.4%}")
    print(f"Median MC max drawdown: {lookup['median_mc_max_drawdown_pct']:.2f}%")
    print(f"P90 MC max drawdown: {lookup['p90_mc_max_drawdown_pct']:.2f}%")
    print(f"P95 MC max drawdown: {lookup['p95_mc_max_drawdown_pct']:.2f}%")
    print(f"Probability max DD >= 25%: {lookup['prob_max_drawdown_ge_25pct']:.2%}")
    print(f"Probability max DD >= 50%: {lookup['prob_max_drawdown_ge_50pct']:.2%}")
    print(f"Probability max DD >= 75%: {lookup['prob_max_drawdown_ge_75pct']:.2%}")
    print(f"Median MC expectancy (Rs/trade): {lookup['median_mc_trade_expectancy_rupees']:.2f}")
    print(f"Median MC expectancy (%/trade): {lookup['median_mc_trade_expectancy_return']:.4%}")
    print("==============================\n")


def run_analysis(
    csv_path,
    output_dir="mc_output",
    n_sims=5000,
    seed=42,
    start_equity=None,
    sort_by_date=True
):
    os.makedirs(output_dir, exist_ok=True)

    df = pd.read_csv(csv_path)

    if sort_by_date and "exit_date" in df.columns:
        try:
            df["exit_date"] = pd.to_datetime(df["exit_date"], errors="coerce")
            df = df.sort_values("exit_date").reset_index(drop=True)
        except Exception:
            pass

    inferred_start_equity = infer_starting_equity(df, user_start_equity=start_equity)

    trade_returns = build_trade_return_series(df)
    pnl_series = build_pnl_series(df, trade_returns, inferred_start_equity)

    min_len = min(len(trade_returns), len(pnl_series))
    trade_returns = trade_returns.iloc[:min_len].to_numpy(dtype=float)
    pnl_series = pnl_series.iloc[:min_len].to_numpy(dtype=float)

    if len(trade_returns) < 5:
        raise ValueError("Too few valid trades after cleaning. Need at least 5 trades.")

    mc = monte_carlo_bootstrap(
        trade_returns=trade_returns,
        n_sims=n_sims,
        start_equity=inferred_start_equity,
        seed=seed
    )

    base_expectancy = summarize_expectancy(pnl_series, trade_returns)
    ret_exp_dist, pnl_exp_dist = monte_carlo_expectancy_distributions(
        mc["sampled_returns"], pnl_series
    )

    plot_equity_paths(
        mc["equity_paths"],
        out_path=os.path.join(output_dir, "equity_paths.png"),
        n_show=200
    )

    plot_drawdown_paths(
        mc["drawdown_paths"],
        out_path=os.path.join(output_dir, "drawdown_paths.png"),
        n_show=200
    )

    plot_max_drawdown_distribution(
        mc["max_dds"],
        out_path=os.path.join(output_dir, "max_drawdown_cdf.png")
    )

    plot_expectancy_distribution(
        ret_exp_dist,
        out_path=os.path.join(output_dir, "expectancy_return_distribution.png"),
        title="Monte Carlo Distribution of Trade Expectancy (Return per Trade)",
        xlab="Expectancy (decimal return per trade)"
    )

    plot_expectancy_distribution(
        pnl_exp_dist,
        out_path=os.path.join(output_dir, "expectancy_rupees_distribution.png"),
        title="Monte Carlo Distribution of Trade Expectancy (Rupees per Trade)",
        xlab="Expectancy (Rs per trade)"
    )

    summary_df = save_summary(
        out_csv=os.path.join(output_dir, "mc_summary.csv"),
        base_expectancy=base_expectancy,
        max_dds=mc["max_dds"],
        final_equity=mc["final_equity"],
        ret_expectancies=ret_exp_dist,
        pnl_expectancies=pnl_exp_dist
    )

    print_console_report(summary_df)

    # Optional: export per-simulation stats
    sim_stats = pd.DataFrame({
        "sim_id": np.arange(len(mc["max_dds"])),
        "final_equity": mc["final_equity"],
        "max_drawdown_pct": mc["max_dds"] * 100,
        "trade_expectancy_return": ret_exp_dist,
        "trade_expectancy_rupees": pnl_exp_dist,
    })
    sim_stats.to_csv(os.path.join(output_dir, "mc_simulation_stats.csv"), index=False)

    return summary_df


def parse_args():
    parser = argparse.ArgumentParser(description="Monte Carlo bootstrap test for trading system trade log CSV.")
    parser.add_argument("--csv", required=True, help="Path to trade log CSV")
    parser.add_argument("--output", default="mc_output", help="Output directory")
    parser.add_argument("--sims", type=int, default=5000, help="Number of Monte Carlo simulations")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--start-equity", type=float, default=None, help="Optional manual starting equity override")
    parser.add_argument("--no-sort", action="store_true", help="Disable sorting by exit_date")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_analysis(
        csv_path=args.csv,
        output_dir=args.output,
        n_sims=args.sims,
        seed=args.seed,
        start_equity=args.start_equity,
        sort_by_date=not args.no_sort
    )