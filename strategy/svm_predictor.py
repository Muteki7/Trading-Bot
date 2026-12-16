from __future__ import annotations
import logging
import joblib
import numpy as np
import pandas as pd
from pathlib import Path

from strategy.svm_features import (
    compute_kama,
    frac_diff_ffd,
    build_candidate_moments,
    fit_heuristic_thresholds,
    apply_heuristic_label,
    cfg_feature_cols,
)

_MODEL_PATH = Path(__file__).parent / "svm_lookback.pkl"
log = logging.getLogger(__name__)


def predict_lookback(df_daily: pd.DataFrame) -> pd.DataFrame:
    """
    Load saved artifact and return preddf:
        date | predictedlookbackclass | predictedlookback

    df_daily must have: date, open, high, low, close columns.
    Called once per poll cycle by signal_v2.generate_signals().
    """
    artifact      = joblib.load(_MODEL_PATH)
    pipeline      = artifact["pipeline"]
    selected_cols = artifact["selected_cols"]
    best_cfg      = artifact["best_cfg"]
    label_map     = artifact["label_map"]

    FFD_D     = artifact.get("ffd_d",     1.0)
    FFD_THRES = artifact.get("ffd_thres", 1e-4)

    inv_label_map = {v: k for k, v in label_map.items()}
    label_to_lb   = {"FAST": 2, "MID": 4, "SLOW": 8}

    # ── Feature build ──────────────────────────────────────────────────
    df = df_daily.copy().sort_values("date").reset_index(drop=True)
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()

    if "kama" not in df.columns:
        df["kama"] = compute_kama(df["close"], n=10, n_fast=2, n_slow=30)

    # ── FFD: use a clean integer-indexed series so FFD output aligns back ──
    if "kama_ret" not in df.columns:
        _kama_log = np.log(df["kama"].replace(0, np.nan))

        # dropna() inside frac_diff_ffd shrinks the index — capture output
        # as a Series and reindex back to df's full integer range so
        # the assignment df["kama_ret"] = ... doesn't silently NaN-fill.
        _ffd_raw = frac_diff_ffd(_kama_log, d=FFD_D, thres=FFD_THRES)

        # _ffd_raw.index contains the integer positions where FFD produced values.
        # Reindex to df's full range so non-computed positions are NaN (not missing).
        df["kama_ret"] = _ffd_raw.reindex(df.index)

        n_valid = df["kama_ret"].notna().sum()
        log.info(f"FFD kama_ret: {n_valid}/{len(df)} valid bars "
                 f"(d={FFD_D:.3f}, thres={FFD_THRES})")

        if n_valid == 0:
            raise ValueError(
                f"FFD produced 0 valid kama_ret values. "
                f"Check that df_daily has sufficient non-NaN KAMA bars. "
                f"kama NaN count: {df['kama'].isna().sum()}, "
                f"total bars: {len(df)}"
            )

    # Only compute the windows we actually need
    needed_windows = sorted({
        best_cfg["mean_w"],
        best_cfg["logvar_w"],
        best_cfg["skew_w"],
        best_cfg["kurt_w"],
    })
    df_feat = build_candidate_moments(df, windows=needed_windows)

    pre_drop = len(df_feat)
    df_feat = df_feat.dropna().reset_index(drop=True)
    log.info(f"build_candidate_moments: {pre_drop} bars → {len(df_feat)} after dropna "
             f"(dropped {pre_drop - len(df_feat)} warmup rows)")

    if len(df_feat) == 0:
        raise ValueError(
            f"df_feat is empty after dropna. "
            f"Input had {pre_drop} bars, windows={needed_windows}. "
            f"Minimum required: max(windows)={max(needed_windows)} bars of valid kama_ret."
        )

    # ── Heuristic regime label ─────────────────────────────────────────
    TRAIN_DAYS  = 504
    train_proxy = df_feat.iloc[max(0, len(df_feat) - TRAIN_DAYS):].copy()
    thr = fit_heuristic_thresholds(train_proxy, best_cfg)
    df_feat["heuristic_regime_label"] = apply_heuristic_label(df_feat, best_cfg, thr)

    # ── Align to training feature schema ──────────────────────────────
    X_live = df_feat[selected_cols + ["heuristic_regime_label"]].copy()
    X_live = pd.get_dummies(X_live, columns=["heuristic_regime_label"], dummy_na=False)

    if hasattr(pipeline, "feature_names_in_"):
        expected_cols = list(pipeline.feature_names_in_)
    else:
        expected_cols = list(X_live.columns)

    X_live = X_live.reindex(columns=expected_cols, fill_value=0)

    if len(X_live) == 0:
        raise ValueError(
            f"X_live is empty after column alignment. "
            f"Expected cols: {expected_cols}. Got cols: {list(X_live.columns)}"
        )

    # ── Predict ────────────────────────────────────────────────────────
    raw_preds      = pipeline.predict(X_live)
    pred_classes   = [inv_label_map[p] for p in raw_preds]
    pred_lookbacks = [label_to_lb[c]   for c in pred_classes]

    preddf = pd.DataFrame({
        "date":                   df_feat["date"].values,
        "predictedlookbackclass": pred_classes,
        "predictedlookback":      pred_lookbacks,
    })

    log.info(
        f"SVM predict_lookback: {len(preddf)} rows | "
        f"latest={preddf['date'].iloc[-1].date()} "
        f"class={pred_classes[-1]} lb={pred_lookbacks[-1]}"
    )

    return preddf