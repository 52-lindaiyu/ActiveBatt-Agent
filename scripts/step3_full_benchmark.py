"""Five-fold, five-seed benchmark with optional external Qwen inference.

Each completed regime, fold and seed is recorded in ledger_stage4.json.
Aggregation writes stage4_full_results.json with the statistical comparisons.
"""

from __future__ import annotations

import sys
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))
if str(CODE_DIR / "src") not in sys.path:
    sys.path.insert(0, str(CODE_DIR / "src"))

import hw_guard  # MUST import before numpy/torch/lightgbm/xgboost!

GUARD = hw_guard.GLOBAL_HW_GUARD

import argparse
import gc
import json
import math
import shutil
import time
import warnings
from typing import Dict, List, Sequence, Tuple

warnings.filterwarnings("ignore", message="X does not have valid feature names")

import numpy as np
from scipy import stats as sp_stats
import torch
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from src import activebatt_config as cfg
from src.agent import (
    FittedQStopPolicy,
    SimplexVoIStopPolicy,
    build_agent_state_matrix,
    fit_train_fingerprint_stats,
    heuristic_width_stop,
)
from src.baselines_full import (
    CausalGRUForecaster,
    CausalResMLP,
    CausalXLSTMForecaster,
    XGBoostCheckpointForecaster,
    predict_generic_neural,
    train_generic_neural_forecaster,
)
from src.checkpoint_ledger import AtomicCheckpointLedger
from src.conformal import AnytimeValidSeqCP, BonferroniSeqCP, MarginalSplitCP
from src.features import SafeStandardizer, extract_causal_checkpoint_features
from src.llm_meta_strategist import recommend_thresholds_batch_local_4bit_llm
from src.models import (
    LightGBMCheckpointForecaster,
    fit_detached_neural_scale,
    predict_causal_moderntcn,
    predict_detached_scale,
    train_causal_moderntcn,
)

THRESHOLDS: Tuple[float, ...] = (0.14, 0.20, 0.26, 0.32, 0.38, 0.45, 0.55, 0.70, 0.90)


def paired_cluster_bootstrap_pvalue(
    err_a: np.ndarray,
    err_b: np.ndarray,
    cluster_ids: np.ndarray | None = None,
    n_boot: int = 10000,
    seed: int = 2026,
) -> float:
    """Two-sided Phipson-Smyth cluster-level ratio-of-sums paired bootstrap p-value.
    When cluster_ids is provided (e.g. protocol_group IDs in GroupKFold), resamples unique clusters
    with replacement and computes sum(diff_c) / sum(n_c) so correlated replicates are NEVER treated
    as independent observations!
    """
    diff = np.asarray(err_a, dtype=np.float64) - np.asarray(err_b, dtype=np.float64)
    n = len(diff)
    if n < 3:
        return 1.0
    rng = np.random.default_rng(seed)

    if cluster_ids is not None:
        _, inv = np.unique(cluster_ids, return_inverse=True)
        n_c = int(inv.max()) + 1
        if n_c < 3:
            return 1.0
        c_sums = np.bincount(inv, weights=diff, minlength=n_c).astype(np.float64)
        c_cnts = np.bincount(inv, minlength=n_c).astype(np.float64)
        c_lo, c_hi = 0, 0
        chunk = 2000
        done = 0
        while done < n_boot:
            b = min(chunk, n_boot - done)
            idx = rng.integers(0, n_c, size=(b, n_c))
            means = np.sum(c_sums[idx], axis=1) / np.maximum(np.sum(c_cnts[idx], axis=1), 1.0)
            c_lo += int(np.sum(means <= 0.0))
            c_hi += int(np.sum(means >= 0.0))
            done += b
    else:
        c_lo, c_hi = 0, 0
        chunk = 2000
        done = 0
        while done < n_boot:
            b = min(chunk, n_boot - done)
            idx = rng.integers(0, n, size=(b, n))
            means = np.mean(diff[idx], axis=1)
            c_lo += int(np.sum(means <= 0.0))
            c_hi += int(np.sum(means >= 0.0))
            done += b

    p_lo = float(c_lo + 1) / float(n_boot + 1)
    p_hi = float(c_hi + 1) / float(n_boot + 1)
    return min(1.0, 2.0 * min(p_lo, p_hi))


def holm_bonferroni(pvals: Dict[str, float]) -> Dict[str, float]:
    items = sorted(pvals.items(), key=lambda x: x[1])
    m = len(items)
    adj: Dict[str, float] = {}
    running_max = 0.0
    for i, (k, p) in enumerate(items):
        val = min(1.0, float(p) * float(m - i))
        running_max = max(running_max, val)
        adj[k] = round(running_max, 6)
    return adj


def nadeau_bengio_ttest(diffs_by_fold: Sequence[float], n_test_frac: float = 0.20, n_train_frac: float = 0.60) -> Dict[str, float]:
    """Nadeau & Bengio (2003) fold-corrected paired t-test (df = K - 1)."""
    arr = np.asarray(diffs_by_fold, dtype=np.float64)
    K = len(arr)
    if K < 2:
        return {"mean_diff": float(np.mean(arr)) if K else 0.0, "t_stat": 0.0, "p_value": 1.0}
    mean_d = float(np.mean(arr))
    var_d = float(np.var(arr, ddof=1))
    corr_var = (1.0 / float(K) + n_test_frac / max(n_train_frac, 1e-6)) * var_d
    if corr_var <= 1e-18:
        return {"mean_diff": round(mean_d, 6), "t_stat": 0.0, "p_value": 1.0}
    t_stat = mean_d / math.sqrt(corr_var)
    p_val = float(2.0 * sp_stats.t.sf(abs(t_stat), df=K - 1))
    p_clean = float(f"{max(p_val, 1e-12):.4e}") if p_val < 1e-5 else round(p_val, 6)
    return {"mean_diff": round(mean_d, 6), "t_stat": round(t_stat, 4), "p_value": p_clean}


def pareto_auc_cost_mae(points: List[Tuple[float, float]], lo: float = 10.0, hi: float = 60.0) -> float:
    pts = sorted(points, key=lambda x: x[0])
    xs = np.array([p[0] for p in pts], dtype=np.float64)
    ys = np.array([p[1] for p in pts], dtype=np.float64)
    grid = np.linspace(lo, hi, 201)
    vals = np.interp(grid, xs, ys)
    return float(np.trapezoid(vals, grid) / (hi - lo)) if hasattr(np, "trapezoid") else float(np.trapz(vals, grid) / (hi - lo))


def interpolate_curve(points: List[Tuple[float, float]], target_x: float) -> float:
    pts = sorted(points, key=lambda x: x[0])
    xs = np.array([p[0] for p in pts], dtype=np.float64)
    ys = np.array([p[1] for p in pts], dtype=np.float64)
    return float(np.interp(target_x, xs, ys))


def interpolate_inverse_frontier(points: List[Tuple[float, float]], target_y: float) -> float:
    """Invert a (cycles -> MAE) curve via its monotonic lower Pareto envelope so non-monotonic
    fixed-K curves never jump across non-adjacent checkpoints."""
    pts = sorted(points, key=lambda x: x[0])
    xs = np.array([p[0] for p in pts], dtype=np.float64)
    ys = np.minimum.accumulate(np.array([p[1] for p in pts], dtype=np.float64))
    # ys is non-increasing with xs -> reverse so xp is non-decreasing for np.interp
    return float(np.interp(target_y, ys[::-1], xs[::-1]))


def eval_stopping(
    y_life: np.ndarray,
    eol: np.ndarray,
    y_soh: np.ndarray,
    m_soh: np.ndarray,
    labs: np.ndarray,
    mu_l: np.ndarray,
    sig_l: np.ndarray,
    mu_s: np.ndarray,
    sig_s: np.ndarray,
    stop_idx: np.ndarray,
    stop_cyc: np.ndarray,
    hit_nat_eol: np.ndarray,
    q_joint_per_cell: np.ndarray,
    q_life_per_cell: np.ndarray,
) -> Dict[str, object]:
    N = len(y_life)
    rows = np.arange(N)
    ml_sel = mu_l[rows, stop_idx]
    sl_sel = sig_l[rows, stop_idx]
    ms_sel = mu_s[rows, stop_idx]
    ss_sel = sig_s[rows, stop_idx]
    ys_sel = y_soh[rows, stop_idx]
    msoh_sel = m_soh[rows, stop_idx]

    err_logl = np.where(hit_nat_eol, 0.0, np.abs(y_life - ml_sel))
    pred_eol = np.clip(np.expm1(ml_sel), 1.0, 20000.0)
    err_rul_cyc = np.where(hit_nat_eol, 0.0, np.abs(eol.astype(np.float64) - pred_eol))
    ape_rul = np.where(hit_nat_eol, 0.0, np.abs(eol.astype(np.float64) - pred_eol) / np.maximum(eol.astype(np.float64), 1.0))

    soh_m = (~hit_nat_eol) & (msoh_sel > 0.5)
    err_soh = np.abs(ys_sel[soh_m] - ms_sel[soh_m]) if soh_m.any() else np.array([0.0])

    sL = np.abs(y_life - ml_sel) / np.maximum(sl_sel, 1e-3)
    sS = np.where(msoh_sel > 0.5, np.abs(ys_sel - ms_sel) / np.maximum(ss_sel, 1e-3), 0.0)
    sJ = np.maximum(sL, sS)

    fin_j = np.isfinite(q_joint_per_cell)
    fin_l = np.isfinite(q_life_per_cell)
    cov_j = np.where(hit_nat_eol, True, np.where(fin_j, sJ <= q_joint_per_cell, True))
    cov_l = np.where(hit_nat_eol, True, np.where(fin_l, sL <= q_life_per_cell, True))

    half_l = np.where(hit_nat_eol, 0.0, np.where(fin_l, q_life_per_cell * sl_sel, np.nan))
    w_l = 2.0 * half_l
    w_j = np.where(hit_nat_eol, 0.0, np.where(fin_j, 2.0 * q_joint_per_cell * sl_sel, np.nan))
    # Winkler90 proper scoring rule on log(1+L) finite intervals
    alpha = 0.10
    miss_dist = np.maximum(0.0, err_logl - np.nan_to_num(half_l, nan=0.0))
    winkler_l = np.where(hit_nat_eol, 0.0, np.where(fin_l, w_l + (2.0 / alpha) * miss_dist, np.nan))

    per_lab = {}
    worst_j, worst_l = 100.0, 100.0
    for lv in np.unique(labs):
        lm = labs == lv
        cj = float(np.mean(cov_j[lm])) * 100.0
        cl = float(np.mean(cov_l[lm])) * 100.0
        worst_j = min(worst_j, cj)
        worst_l = min(worst_l, cl)
        per_lab[str(lv)] = {
            "n": int(lm.sum()),
            "mean_cycles": round(float(np.mean(stop_cyc[lm])), 2),
            "logL_mae": round(float(np.mean(err_logl[lm])), 4),
            "rul_mape_pct": round(float(np.mean(ape_rul[lm])) * 100.0, 2),
            "joint_picp90_pct": round(cj, 2),
            "life_picp90_pct": round(cl, 2),
        }

    return {
        "mean_cycles": round(float(np.mean(stop_cyc)), 3),
        "p50_cycles": round(float(np.median(stop_cyc)), 1),
        "nat_eol_pct": round(float(np.mean(hit_nat_eol)) * 100.0, 2),
        "logL_mae": round(float(np.mean(err_logl)), 5),
        "logL_rmse": round(float(np.sqrt(np.mean(err_logl ** 2))), 5),
        "rul_mae_cyc": round(float(np.mean(err_rul_cyc)), 2),
        "rul_mape_pct": round(float(np.mean(ape_rul)) * 100.0, 2),
        "soh_mae_pp": round(float(np.mean(err_soh)), 3),
        "joint_picp90_pct": round(float(np.mean(cov_j)) * 100.0, 2),
        "life_picp90_pct": round(float(np.mean(cov_l)) * 100.0, 2),
        "worst_lab_picp90_pct": round(worst_j, 2),
        "worst_lab_life_picp90_pct": round(worst_l, 2),
        "w90_joint_logL": round(float(np.mean(w_j[np.isfinite(w_j)])) if np.isfinite(w_j).any() else 0.0, 4),
        "w90_life_logL": round(float(np.mean(w_l[np.isfinite(w_l)])) if np.isfinite(w_l).any() else 0.0, 4),
        "winkler90_life": round(float(np.mean(winkler_l[np.isfinite(winkler_l)])) if np.isfinite(winkler_l).any() else 0.0, 4),
        "inf_rate_pct": round(float(np.mean((~hit_nat_eol) & (~fin_j))) * 100.0, 2),
        "per_lab": per_lab,
        "err_logl_vec": [round(float(x), 6) for x in err_logl],
        "stop_cyc_vec": [int(x) for x in stop_cyc],
    }


def mirror_to_drive(src_file: Path, drive_dir: Path | None) -> None:
    if drive_dir is None or not src_file.is_file():
        return
    drive_dir.mkdir(parents=True, exist_ok=True)
    dst = drive_dir / src_file.name
    tmp = drive_dir / (src_file.name + ".tmp")
    shutil.copy2(src_file, tmp)
    tmp.replace(dst)


def inner_oof_predictions(
    idx_dev: np.ndarray,
    X_seq_n: np.ndarray,
    X_tab_n: np.ndarray,
    y_life: np.ndarray,
    y_soh: np.ndarray,
    m_soh: np.ndarray,
    alive: np.ndarray,
    labs: np.ndarray,
    groups: np.ndarray,
    use_group: bool,
    seed: int,
    epochs_oof: int,
) -> Dict[str, np.ndarray]:
    """100% Symmetric 3-fold inner OOF strictly inside dev = train U val_es (0% cal_cp contact)
    for ALL 6 base engines so EVERY engine gets identical sample-size Stage-2 scale parity!"""
    n_dev = len(idx_dev)
    M = len(cfg.CHECKPOINTS)
    out = {
        k: np.zeros((n_dev, M), dtype=np.float32)
        for k in (
            "ml_lgb", "ms_lgb",
            "ml_xgb", "ms_xgb",
            "ml_mlp", "ms_mlp",
            "ml_gru", "ms_gru",
            "ml_xl", "ms_xl",
            "ml_tcn", "ms_tcn",
        )
    }

    if use_group:
        sp = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=seed + 99)
        it = sp.split(np.zeros(n_dev), labs[idx_dev], groups[idx_dev])
    else:
        sp = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed + 99)
        it = sp.split(np.zeros(n_dev), labs[idx_dev])

    for k, (tr_r, va_r) in enumerate(it):
        g_tr, g_va = idx_dev[tr_r], idx_dev[va_r]
        lgb_k = LightGBMCheckpointForecaster(seed=seed + 17 * k).fit(
            X_tab_n[g_tr], y_life[g_tr], y_soh[g_tr], m_soh[g_tr], alive[g_tr],
            X_tab_n[g_va], y_life[g_va], y_soh[g_va], m_soh[g_va], alive[g_va],
        )
        out["ml_lgb"][va_r], out["ms_lgb"][va_r] = lgb_k.predict(X_tab_n[g_va])

        xgb_k = XGBoostCheckpointForecaster(seed=seed + 23 * k).fit(
            X_tab_n[g_tr], y_life[g_tr], y_soh[g_tr], m_soh[g_tr], alive[g_tr],
            X_tab_n[g_va], y_life[g_va], y_soh[g_va], m_soh[g_va], alive[g_va],
        )
        out["ml_xgb"][va_r], out["ms_xgb"][va_r] = xgb_k.predict(X_tab_n[g_va])

        mlp_k, st_m = train_generic_neural_forecaster(
            CausalResMLP(in_dim=X_tab_n.shape[-1]), X_tab_n[g_tr], y_life[g_tr], y_soh[g_tr], m_soh[g_tr], alive[g_tr],
            X_tab_n[g_va], y_life[g_va], y_soh[g_va], m_soh[g_va], alive[g_va],
            seed=seed + 29 * k, epochs=epochs_oof,
        )
        out["ml_mlp"][va_r], out["ms_mlp"][va_r], _ = predict_generic_neural(mlp_k, st_m, X_tab_n[g_va])

        gru_k, st_g = train_generic_neural_forecaster(
            CausalGRUForecaster(in_channels=X_seq_n.shape[-1]), X_seq_n[g_tr], y_life[g_tr], y_soh[g_tr], m_soh[g_tr], alive[g_tr],
            X_seq_n[g_va], y_life[g_va], y_soh[g_va], m_soh[g_va], alive[g_va],
            seed=seed + 37 * k, epochs=epochs_oof,
        )
        out["ml_gru"][va_r], out["ms_gru"][va_r], _ = predict_generic_neural(gru_k, st_g, X_seq_n[g_va])

        xl_k, st_x = train_generic_neural_forecaster(
            CausalXLSTMForecaster(in_channels=X_seq_n.shape[-1]), X_seq_n[g_tr], y_life[g_tr], y_soh[g_tr], m_soh[g_tr], alive[g_tr],
            X_seq_n[g_va], y_life[g_va], y_soh[g_va], m_soh[g_va], alive[g_va],
            seed=seed + 41 * k, epochs=epochs_oof,
        )
        out["ml_xl"][va_r], out["ms_xl"][va_r], _ = predict_generic_neural(xl_k, st_x, X_seq_n[g_va])

        tcn_k, st_k = train_causal_moderntcn(
            X_seq_n[g_tr], y_life[g_tr], y_soh[g_tr], m_soh[g_tr], alive[g_tr],
            X_seq_n[g_va], y_life[g_va], y_soh[g_va], m_soh[g_va], alive[g_va],
            seed=seed + 31 * k, epochs=epochs_oof,
        )
        out["ml_tcn"][va_r], out["ms_tcn"][va_r], _ = predict_causal_moderntcn(tcn_k, st_k, X_seq_n[g_va])
        del lgb_k, xgb_k, mlp_k, gru_k, xl_k, tcn_k
    return out


def run_single_unit(
    regime_name: str,
    use_group: bool,
    fold: int,
    seed: int,
    X_seq: np.ndarray,
    X_tab: np.ndarray,
    y_life: np.ndarray,
    eol: np.ndarray,
    y_soh: np.ndarray,
    m_soh: np.ndarray,
    alive: np.ndarray,
    labs: np.ndarray,
    groups: np.ndarray,
    cell_ids: np.ndarray,
    splits: np.ndarray,
    epochs: int,
    ext_data: dict | None = None,
    do_xai_and_latency: bool = False,
) -> dict:
    sf = splits[fold]
    idx_tr = np.where(sf == 0)[0]
    idx_va = np.where(sf == 1)[0]
    idx_dev = np.concatenate([idx_tr, idx_va])
    idx_ca = np.where(sf == 2)[0]
    idx_te = np.where(sf == 3)[0]

    std_seq = SafeStandardizer().fit(X_seq[idx_tr])
    std_tab = SafeStandardizer().fit(X_tab[idx_tr])
    X_seq_n = std_seq.transform(X_seq)
    X_tab_n = std_tab.transform(X_tab)
    fp_mu, fp_sd = fit_train_fingerprint_stats(X_tab_n[idx_tr])

    GUARD.check(f"{regime_name}_f{fold}_s{seed}_oof")
    oof = inner_oof_predictions(
        idx_dev, X_seq_n, X_tab_n, y_life, y_soh, m_soh, alive, labs, groups,
        use_group=use_group, seed=seed, epochs_oof=min(epochs, max(2, epochs - 15)),
    )

    # Fit all 6 base model families cleanly on train (early stopped on val_es)
    tcn, tcn_st = train_causal_moderntcn(
        X_seq_n[idx_tr], y_life[idx_tr], y_soh[idx_tr], m_soh[idx_tr], alive[idx_tr],
        X_seq_n[idx_va], y_life[idx_va], y_soh[idx_va], m_soh[idx_va], alive[idx_va],
        seed=seed, epochs=epochs,
    )
    l_sd, s_sd = tcn_st["l_sd"], tcn_st["s_sd"]
    ml_tcn_ca, ms_tcn_ca, z_tcn_ca = predict_causal_moderntcn(tcn, tcn_st, X_seq_n[idx_ca])
    ml_tcn_te, ms_tcn_te, z_tcn_te = predict_causal_moderntcn(tcn, tcn_st, X_seq_n[idx_te])

    lgbm = LightGBMCheckpointForecaster(seed=seed).fit(
        X_tab_n[idx_tr], y_life[idx_tr], y_soh[idx_tr], m_soh[idx_tr], alive[idx_tr],
        X_tab_n[idx_va], y_life[idx_va], y_soh[idx_va], m_soh[idx_va], alive[idx_va],
    )
    ml_lgb_ca, ms_lgb_ca = lgbm.predict(X_tab_n[idx_ca])
    ml_lgb_te, ms_lgb_te = lgbm.predict(X_tab_n[idx_te])

    xgbm = XGBoostCheckpointForecaster(seed=seed).fit(
        X_tab_n[idx_tr], y_life[idx_tr], y_soh[idx_tr], m_soh[idx_tr], alive[idx_tr],
        X_tab_n[idx_va], y_life[idx_va], y_soh[idx_va], m_soh[idx_va], alive[idx_va],
    )
    ml_xgb_ca, ms_xgb_ca = xgbm.predict(X_tab_n[idx_ca])
    ml_xgb_te, ms_xgb_te = xgbm.predict(X_tab_n[idx_te])

    resmlp, mlp_st = train_generic_neural_forecaster(
        CausalResMLP(in_dim=X_tab_n.shape[-1]), X_tab_n[idx_tr], y_life[idx_tr], y_soh[idx_tr], m_soh[idx_tr], alive[idx_tr],
        X_tab_n[idx_va], y_life[idx_va], y_soh[idx_va], m_soh[idx_va], alive[idx_va], seed=seed, epochs=epochs,
    )
    ml_mlp_ca, ms_mlp_ca, _ = predict_generic_neural(resmlp, mlp_st, X_tab_n[idx_ca])
    ml_mlp_te, ms_mlp_te, _ = predict_generic_neural(resmlp, mlp_st, X_tab_n[idx_te])
    ml_mlp_va, ms_mlp_va, _ = predict_generic_neural(resmlp, mlp_st, X_tab_n[idx_va])

    gru, gru_st = train_generic_neural_forecaster(
        CausalGRUForecaster(in_channels=X_seq_n.shape[-1]), X_seq_n[idx_tr], y_life[idx_tr], y_soh[idx_tr], m_soh[idx_tr], alive[idx_tr],
        X_seq_n[idx_va], y_life[idx_va], y_soh[idx_va], m_soh[idx_va], alive[idx_va], seed=seed, epochs=epochs,
    )
    ml_gru_ca, ms_gru_ca, _ = predict_generic_neural(gru, gru_st, X_seq_n[idx_ca])
    ml_gru_te, ms_gru_te, _ = predict_generic_neural(gru, gru_st, X_seq_n[idx_te])
    ml_gru_va, ms_gru_va, _ = predict_generic_neural(gru, gru_st, X_seq_n[idx_va])

    xlstm, xlstm_st = train_generic_neural_forecaster(
        CausalXLSTMForecaster(in_channels=X_seq_n.shape[-1]), X_seq_n[idx_tr], y_life[idx_tr], y_soh[idx_tr], m_soh[idx_tr], alive[idx_tr],
        X_seq_n[idx_va], y_life[idx_va], y_soh[idx_va], m_soh[idx_va], alive[idx_va], seed=seed, epochs=epochs,
    )
    ml_xl_ca, ms_xl_ca, _ = predict_generic_neural(xlstm, xlstm_st, X_seq_n[idx_ca])
    ml_xl_te, ms_xl_te, _ = predict_generic_neural(xlstm, xlstm_st, X_seq_n[idx_te])
    ml_xl_va, ms_xl_va, _ = predict_generic_neural(xlstm, xlstm_st, X_seq_n[idx_va])

    # Dual-Engine Ensemble (LGB + ModernTCN)
    ml_ens_oof = 0.65 * oof["ml_lgb"] + 0.35 * oof["ml_tcn"]
    ms_ens_oof = 0.35 * oof["ms_lgb"] + 0.65 * oof["ms_tcn"]
    ml_ens_ca = 0.65 * ml_lgb_ca + 0.35 * ml_tcn_ca
    ms_ens_ca = 0.35 * ms_lgb_ca + 0.65 * ms_tcn_ca
    ml_ens_te = 0.65 * ml_lgb_te + 0.35 * ml_tcn_te
    ms_ens_te = 0.35 * ms_lgb_te + 0.65 * ms_tcn_te

    dis_oof = np.abs(oof["ml_tcn"] - oof["ml_lgb"])
    dis_ca = np.abs(ml_tcn_ca - ml_lgb_ca)
    dis_te = np.abs(ml_tcn_te - ml_lgb_te)

    # Detached Stage-2 scale heads (fitted strictly on dev OOF / val_es, ZERO cal_cp contact!)
    def fit_pred_scale(f_fit, ml_fit, ms_fit, idx_fit, f_ca, f_te, s_off):
        sc = fit_detached_neural_scale(
            f_fit, y_life[idx_fit, None] - ml_fit, y_soh[idx_fit] - ms_fit,
            m_soh[idx_fit], alive[idx_fit], l_sd, s_sd, seed=seed + s_off,
        )
        return sc, predict_detached_scale(sc, f_fit, l_sd, s_sd), predict_detached_scale(sc, f_ca, l_sd, s_sd), predict_detached_scale(sc, f_te, l_sd, s_sd)

    sc_lgb, (sl_lgb_oof, ss_lgb_oof), (sl_lgb_ca, ss_lgb_ca), (sl_lgb_te, ss_lgb_te) = fit_pred_scale(X_tab_n[idx_dev], oof["ml_lgb"], oof["ms_lgb"], idx_dev, X_tab_n[idx_ca], X_tab_n[idx_te], 7)
    sc_xgb, (sl_xgb_oof, ss_xgb_oof), (sl_xgb_ca, ss_xgb_ca), (sl_xgb_te, ss_xgb_te) = fit_pred_scale(X_tab_n[idx_dev], oof["ml_xgb"], oof["ms_xgb"], idx_dev, X_tab_n[idx_ca], X_tab_n[idx_te], 11)
    # 100% Symmetric coordinate-aligned Stage-2 scales fitted on 3-fold dev OOF for ALL 6 single engines!
    sc_tcn, (sl_tcn_oof, ss_tcn_oof), (sl_tcn_ca, ss_tcn_ca), (sl_tcn_te, ss_tcn_te) = fit_pred_scale(X_tab_n[idx_dev], oof["ml_tcn"], oof["ms_tcn"], idx_dev, X_tab_n[idx_ca], X_tab_n[idx_te], 13)
    sf_ens_oof = np.concatenate([X_tab_n[idx_dev], (dis_oof / max(l_sd, 1e-4))[..., None]], axis=-1)
    sf_ens_ca = np.concatenate([X_tab_n[idx_ca], (dis_ca / max(l_sd, 1e-4))[..., None]], axis=-1)
    sf_ens_te = np.concatenate([X_tab_n[idx_te], (dis_te / max(l_sd, 1e-4))[..., None]], axis=-1)
    sc_ens, (sl_ens_oof, ss_ens_oof), (sl_ens_ca, ss_ens_ca), (sl_ens_te, ss_ens_te) = fit_pred_scale(sf_ens_oof, ml_ens_oof, ms_ens_oof, idx_dev, sf_ens_ca, sf_ens_te, 23)
    sc_mlp, _, (sl_mlp_ca, ss_mlp_ca), (sl_mlp_te, ss_mlp_te) = fit_pred_scale(X_tab_n[idx_dev], oof["ml_mlp"], oof["ms_mlp"], idx_dev, X_tab_n[idx_ca], X_tab_n[idx_te], 29)
    sc_gru, _, (sl_gru_ca, ss_gru_ca), (sl_gru_te, ss_gru_te) = fit_pred_scale(X_tab_n[idx_dev], oof["ml_gru"], oof["ms_gru"], idx_dev, X_tab_n[idx_ca], X_tab_n[idx_te], 31)
    sc_xl, _, (sl_xl_ca, ss_xl_ca), (sl_xl_te, ss_xl_te) = fit_pred_scale(X_tab_n[idx_dev], oof["ml_xl"], oof["ms_xl"], idx_dev, X_tab_n[idx_ca], X_tab_n[idx_te], 37)

    # Calibrate strictly on independent cal_cp!
    fp_ca = X_tab_n[idx_ca][:, 0, :][:, [5, 8, 18, 20, 27, 39]]

    def fit_any(ml_c, sl_c, ms_c, ss_c):
        return AnytimeValidSeqCP(alpha=0.10).fit(
            y_life[idx_ca], ml_c, sl_c, y_soh[idx_ca], ms_c, ss_c,
            m_soh[idx_ca], alive[idx_ca], labs=labs[idx_ca], fingerprints=fp_ca,
        )

    cp_lgb = fit_any(ml_lgb_ca, sl_lgb_ca, ms_lgb_ca, ss_lgb_ca)
    cp_xgb = fit_any(ml_xgb_ca, sl_xgb_ca, ms_xgb_ca, ss_xgb_ca)
    cp_mlp = fit_any(ml_mlp_ca, sl_mlp_ca, ms_mlp_ca, ss_mlp_ca)
    cp_gru = fit_any(ml_gru_ca, sl_gru_ca, ms_gru_ca, ss_gru_ca)
    cp_xl = fit_any(ml_xl_ca, sl_xl_ca, ms_xl_ca, ss_xl_ca)
    cp_tcn = fit_any(ml_tcn_ca, sl_tcn_ca, ms_tcn_ca, ss_tcn_ca)
    cp_ens = fit_any(ml_ens_ca, sl_ens_ca, ms_ens_ca, ss_ens_ca)

    cp_mar_ens = MarginalSplitCP(alpha=0.10).fit(y_life[idx_ca], ml_ens_ca, sl_ens_ca, y_soh[idx_ca], ms_ens_ca, ss_ens_ca, m_soh[idx_ca], alive[idx_ca])
    cp_mar_life = MarginalSplitCP(alpha=0.10).fit(y_life[idx_ca], ml_ens_ca, sl_ens_ca, y_soh[idx_ca], ms_ens_ca, ss_ens_ca, np.zeros_like(m_soh[idx_ca]), alive[idx_ca])
    cp_bon_ens = BonferroniSeqCP(alpha=0.10).fit(y_life[idx_ca], ml_ens_ca, sl_ens_ca, y_soh[idx_ca], ms_ens_ca, ss_ens_ca, m_soh[idx_ca], alive[idx_ca])
    cp_bon_life = BonferroniSeqCP(alpha=0.10).fit(y_life[idx_ca], ml_ens_ca, sl_ens_ca, y_soh[idx_ca], ms_ens_ca, ss_ens_ca, np.zeros_like(m_soh[idx_ca]), alive[idx_ca])

    # Evaluate Fixed-K across all 7 engines
    fixed_res: Dict[str, Dict[str, dict]] = {}
    engines_map = {
        "lgb": (ml_lgb_te, sl_lgb_te, ms_lgb_te, ss_lgb_te, cp_lgb),
        "xgb": (ml_xgb_te, sl_xgb_te, ms_xgb_te, ss_xgb_te, cp_xgb),
        "resmlp": (ml_mlp_te, sl_mlp_te, ms_mlp_te, ss_mlp_te, cp_mlp),
        "gru": (ml_gru_te, sl_gru_te, ms_gru_te, ss_gru_te, cp_gru),
        "xlstm": (ml_xl_te, sl_xl_te, ms_xl_te, ss_xl_te, cp_xl),
        "tcn": (ml_tcn_te, sl_tcn_te, ms_tcn_te, ss_tcn_te, cp_tcn),
        "ens": (ml_ens_te, sl_ens_te, ms_ens_te, ss_ens_te, cp_ens),
    }
    for ename, (ml_t, sl_t, ms_t, ss_t, cpo) in engines_map.items():
        fixed_res[ename] = {}
        for mi, cp_val in enumerate(cfg.CHECKPOINTS):
            nat = alive[idx_te, mi] == 0
            s_idx = np.full(len(idx_te), mi, dtype=np.int32)
            s_cyc = np.where(nat, eol[idx_te], cp_val).astype(np.int32)
            fixed_res[ename][str(cp_val)] = eval_stopping(
                y_life[idx_te], eol[idx_te], y_soh[idx_te], m_soh[idx_te], labs[idx_te],
                ml_t, sl_t, ms_t, ss_t, s_idx, s_cyc, nat,
                np.full(len(idx_te), cpo.q_global_), np.full(len(idx_te), cpo.q_life_),
            )

    # Fit Simplex-VoI StopAgents strictly on dev OOF (0% cal_cp!)
    st_lgb_dev = build_agent_state_matrix(X_tab_n[idx_dev], oof["ml_lgb"], sl_lgb_oof, oof["ms_lgb"], ss_lgb_oof, l_sd, s_sd, fp_mu, fp_sd)
    st_lgb_te = build_agent_state_matrix(X_tab_n[idx_te], ml_lgb_te, sl_lgb_te, ms_lgb_te, ss_lgb_te, l_sd, s_sd, fp_mu, fp_sd)

    st_xgb_dev = build_agent_state_matrix(X_tab_n[idx_dev], oof["ml_xgb"], sl_xgb_oof, oof["ms_xgb"], ss_xgb_oof, l_sd, s_sd, fp_mu, fp_sd)
    st_xgb_te = build_agent_state_matrix(X_tab_n[idx_te], ml_xgb_te, sl_xgb_te, ms_xgb_te, ss_xgb_te, l_sd, s_sd, fp_mu, fp_sd)

    st_ens_dev = build_agent_state_matrix(X_tab_n[idx_dev], ml_ens_oof, sl_ens_oof, ms_ens_oof, ss_ens_oof, l_sd, s_sd, fp_mu, fp_sd, epistemic_disagree=dis_oof)
    st_ens_te = build_agent_state_matrix(X_tab_n[idx_te], ml_ens_te, sl_ens_te, ms_ens_te, ss_ens_te, l_sd, s_sd, fp_mu, fp_sd, epistemic_disagree=dis_te)

    voi_lgb = SimplexVoIStopPolicy().fit(st_lgb_dev, y_life[idx_dev], eol[idx_dev], oof["ml_lgb"], alive[idx_dev], seed=seed)
    voi_xgb = SimplexVoIStopPolicy().fit(st_xgb_dev, y_life[idx_dev], eol[idx_dev], oof["ml_xgb"], alive[idx_dev], seed=seed)
    voi_ens = SimplexVoIStopPolicy().fit(st_ens_dev, y_life[idx_dev], eol[idx_dev], ml_ens_oof, alive[idx_dev], seed=seed)

    agent_res: Dict[str, Dict[str, dict]] = {
        k: {} for k in (
            "active_lgb", "active_xgb", "active_ens", "active_ens_fittedq",
            "active_ens_marginal_cp", "active_ens_bonf_cp", "active_ens_mondrian",
            "heuristic_ens", "heuristic_ens_marginal_cp",
        )
    }
    fq_lambdas = (0.01, 0.04, 0.09, 0.16, 0.25, 0.38, 0.58, 0.90, 1.40)
    for idx_t, thr in enumerate(THRESHOLDS):
        ts = str(thr)
        lam_fq = fq_lambdas[idx_t]
        pol_fq = FittedQStopPolicy(lambda_cost=lam_fq, ridge_alpha=40.0, enable_escalate=False).fit(
            st_ens_dev, y_life[idx_dev], eol[idx_dev], ml_ens_oof, sl_ens_oof, y_soh[idx_dev], ms_ens_oof, ss_ens_oof,
            m_soh[idx_dev], alive[idx_dev], l_sd, s_sd,
        )
        si_fq, sc_fq, ne_fq, _ = pol_fq.decide(st_ens_te, alive[idx_te], eol[idx_te])
        agent_res["active_ens_fittedq"][ts] = eval_stopping(
            y_life[idx_te], eol[idx_te], y_soh[idx_te], m_soh[idx_te], labs[idx_te],
            ml_ens_te, sl_ens_te, ms_ens_te, ss_ens_te, si_fq, sc_fq, ne_fq,
            np.full(len(idx_te), cp_ens.q_global_), np.full(len(idx_te), cp_ens.q_life_),
        )
        si_l, sc_l, ne_l = voi_lgb.decide_at_threshold(st_lgb_te, thr, alive[idx_te], eol[idx_te])
        agent_res["active_lgb"][ts] = eval_stopping(
            y_life[idx_te], eol[idx_te], y_soh[idx_te], m_soh[idx_te], labs[idx_te],
            ml_lgb_te, sl_lgb_te, ms_lgb_te, ss_lgb_te, si_l, sc_l, ne_l,
            np.full(len(idx_te), cp_lgb.q_global_), np.full(len(idx_te), cp_lgb.q_life_),
        )
        si_x, sc_x, ne_x = voi_xgb.decide_at_threshold(st_xgb_te, thr, alive[idx_te], eol[idx_te])
        agent_res["active_xgb"][ts] = eval_stopping(
            y_life[idx_te], eol[idx_te], y_soh[idx_te], m_soh[idx_te], labs[idx_te],
            ml_xgb_te, sl_xgb_te, ms_xgb_te, ss_xgb_te, si_x, sc_x, ne_x,
            np.full(len(idx_te), cp_xgb.q_global_), np.full(len(idx_te), cp_xgb.q_life_),
        )

        si_e, sc_e, ne_e = voi_ens.decide_at_threshold(st_ens_te, thr, alive[idx_te], eol[idx_te])
        agent_res["active_ens"][ts] = eval_stopping(
            y_life[idx_te], eol[idx_te], y_soh[idx_te], m_soh[idx_te], labs[idx_te],
            ml_ens_te, sl_ens_te, ms_ens_te, ss_ens_te, si_e, sc_e, ne_e,
            np.full(len(idx_te), cp_ens.q_global_), np.full(len(idx_te), cp_ens.q_life_),
        )
        agent_res["active_ens_marginal_cp"][ts] = eval_stopping(
            y_life[idx_te], eol[idx_te], y_soh[idx_te], m_soh[idx_te], labs[idx_te],
            ml_ens_te, sl_ens_te, ms_ens_te, ss_ens_te, si_e, sc_e, ne_e,
            cp_mar_ens.q_by_cp_[si_e], cp_mar_life.q_by_cp_[si_e],
        )
        agent_res["active_ens_bonf_cp"][ts] = eval_stopping(
            y_life[idx_te], eol[idx_te], y_soh[idx_te], m_soh[idx_te], labs[idx_te],
            ml_ens_te, sl_ens_te, ms_ens_te, ss_ens_te, si_e, sc_e, ne_e,
            cp_bon_ens.q_by_cp_[si_e], cp_bon_life.q_by_cp_[si_e],
        )
        q_mon_j = np.array([cp_ens.threshold_for_lab(str(lv), use_mondrian=True) for lv in labs[idx_te]], dtype=np.float64)
        q_mon_l = np.array([cp_ens.threshold_for_lab_life(str(lv), use_mondrian=True) for lv in labs[idx_te]], dtype=np.float64)
        agent_res["active_ens_mondrian"][ts] = eval_stopping(
            y_life[idx_te], eol[idx_te], y_soh[idx_te], m_soh[idx_te], labs[idx_te],
            ml_ens_te, sl_ens_te, ms_ens_te, ss_ens_te, si_e, sc_e, ne_e, q_mon_j, q_mon_l,
        )

        si_h, sc_h, ne_h = heuristic_width_stop(sl_ens_te, l_sd, thr, alive[idx_te], eol[idx_te])
        agent_res["heuristic_ens"][ts] = eval_stopping(
            y_life[idx_te], eol[idx_te], y_soh[idx_te], m_soh[idx_te], labs[idx_te],
            ml_ens_te, sl_ens_te, ms_ens_te, ss_ens_te, si_h, sc_h, ne_h,
            np.full(len(idx_te), cp_ens.q_global_), np.full(len(idx_te), cp_ens.q_life_),
        )
        agent_res["heuristic_ens_marginal_cp"][ts] = eval_stopping(
            y_life[idx_te], eol[idx_te], y_soh[idx_te], m_soh[idx_te], labs[idx_te],
            ml_ens_te, sl_ens_te, ms_ens_te, ss_ens_te, si_h, sc_h, ne_h,
            cp_mar_ens.q_by_cp_[si_h], cp_mar_life.q_by_cp_[si_h],
        )

    # External Zero-Contact 6 Labs
    ext_out = None
    if ext_data is not None:
        e_seq_n = std_seq.transform(ext_data["X_seq"])
        e_tab_n = std_tab.transform(ext_data["X_tab"])
        ml_t_e, ms_t_e, _ = predict_causal_moderntcn(tcn, tcn_st, e_seq_n)
        ml_l_e, ms_l_e = lgbm.predict(e_tab_n)
        ml_e = 0.65 * ml_l_e + 0.35 * ml_t_e
        ms_e = 0.35 * ms_l_e + 0.65 * ms_t_e
        dis_e = np.abs(ml_t_e - ml_l_e)
        sf_e = np.concatenate([e_tab_n, (dis_e / max(l_sd, 1e-4))[..., None]], axis=-1)
        sl_e, ss_e = predict_detached_scale(sc_ens, sf_e, l_sd, s_sd)
        st_e = build_agent_state_matrix(e_tab_n, ml_e, sl_e, ms_e, ss_e, l_sd, s_sd, fp_mu, fp_sd, epistemic_disagree=dis_e)
        si_e2, sc_e2, ne_e2 = voi_ens.decide_at_threshold(st_e, 0.38, ext_data["alive"], ext_data["eol"])
        fp_e = e_tab_n[:, 0, :][:, [5, 8, 18, 20, 27, 39]]
        wcp_res = [cp_ens.wcp_threshold(fp_e[k]) for k in range(len(fp_e))]
        q_wcp_j = np.array([r[0] for r in wcp_res], dtype=np.float64)
        q_wcp_l = np.array([r[1] for r in wcp_res], dtype=np.float64)
        ext_sweep = {}
        for thr in THRESHOLDS:
            ts = str(thr)
            si_et, sc_et, ne_et = voi_ens.decide_at_threshold(st_e, thr, ext_data["alive"], ext_data["eol"])
            ext_sweep[ts] = eval_stopping(
                ext_data["y_life"], ext_data["eol"], ext_data["y_soh"], ext_data["m_soh"], ext_data["labs"],
                ml_e, sl_e, ms_e, ss_e, si_et, sc_et, ne_et, q_wcp_j, q_wcp_l,
            )
            ext_sweep[ts].pop("err_logl_vec", None)
        ext_fixed = {}
        for k_cp in (20, 30, 50):
            ci_k = cfg.CHECKPOINTS.index(k_cp)
            ne_fk = ext_data["alive"][:, ci_k] == 0
            si_fk = np.full(len(ext_data["eol"]), ci_k, dtype=np.int32)
            sc_fk = np.where(ne_fk, ext_data["eol"], k_cp).astype(np.int32)
            ext_fixed[str(k_cp)] = eval_stopping(
                ext_data["y_life"], ext_data["eol"], ext_data["y_soh"], ext_data["m_soh"], ext_data["labs"],
                ml_e, sl_e, ms_e, ss_e, si_fk, sc_fk, ne_fk, q_wcp_j, q_wcp_l,
            )
            ext_fixed[str(k_cp)].pop("err_logl_vec", None)
        ext_out = {
            "active_global_cp": eval_stopping(
                ext_data["y_life"], ext_data["eol"], ext_data["y_soh"], ext_data["m_soh"], ext_data["labs"],
                ml_e, sl_e, ms_e, ss_e, si_e2, sc_e2, ne_e2,
                np.full(len(fp_e), cp_ens.q_global_), np.full(len(fp_e), cp_ens.q_life_),
            ),
            "active_wcp": eval_stopping(
                ext_data["y_life"], ext_data["eol"], ext_data["y_soh"], ext_data["m_soh"], ext_data["labs"],
                ml_e, sl_e, ms_e, ss_e, si_e2, sc_e2, ne_e2, q_wcp_j, q_wcp_l,
            ),
            "active_wcp_sweep": ext_sweep,
            "fixed_ens_wcp": ext_fixed,
        }
        ext_out["active_global_cp"].pop("err_logl_vec", None)
        ext_out["active_wcp"].pop("err_logl_vec", None)

    # Optional XAI + Latency + Representative Cell Traces (run once on Fold 0 Seed 42)
    xai_out = None
    if do_xai_and_latency:
        # 1. Feature-Group Permutation XAI on test set (at thr=0.38)
        feat_groups = {
            "capacity_fade_slope": list(range(0, 17)),
            "rebound_and_noise": list(range(17, 21)),
            "ce_and_crate": list(range(21, 27)),
            "affine_voltage_shape": list(range(27, 44)),
            "temp_mask_and_progress": list(range(44, 51)),
        }
        base_mae = agent_res["active_ens"]["0.38"]["logL_mae"]
        perm_imp = {}
        rng_x = np.random.default_rng(2026)
        for gname, cols in feat_groups.items():
            deltas = []
            for _ in range(5):
                xt_p = X_tab_n[idx_te].copy()
                pidx = rng_x.permutation(len(idx_te))
                xt_p[:, :, cols] = xt_p[pidx][:, :, cols]
                ml_lp, ms_lp = lgbm.predict(xt_p)
                ml_ep = 0.65 * ml_lp + 0.35 * ml_tcn_te
                ms_ep = 0.35 * ms_lp + 0.65 * ms_tcn_te
                disp = np.abs(ml_tcn_te - ml_lp)
                sl_ep, ss_ep = predict_detached_scale(sc_ens, np.concatenate([xt_p, (disp / max(l_sd, 1e-4))[..., None]], axis=-1), l_sd, s_sd)
                st_p = build_agent_state_matrix(xt_p, ml_ep, sl_ep, ms_ep, ss_ep, l_sd, s_sd, fp_mu, fp_sd, epistemic_disagree=disp)
                sip, scp, nep = voi_ens.decide_at_threshold(st_p, 0.38, alive[idx_te], eol[idx_te])
                res_p = eval_stopping(
                    y_life[idx_te], eol[idx_te], y_soh[idx_te], m_soh[idx_te], labs[idx_te],
                    ml_ep, sl_ep, ms_ep, ss_ep, sip, scp, nep,
                    np.full(len(idx_te), cp_ens.q_global_), np.full(len(idx_te), cp_ens.q_life_),
                )
                deltas.append(res_p["logL_mae"] - base_mae)
            perm_imp[gname] = round(float(np.mean(deltas)), 5)

        # 2. Representative Cell Traces (1 per internal lab for Figure 4!)
        si_rep, sc_rep, ne_rep = voi_ens.decide_at_threshold(st_ens_te, 0.38, alive[idx_te], eol[idx_te])
        traces = []
        for lv in cfg.INTERNAL_LABS:
            cands = np.where(labs[idx_te] == lv)[0]
            if len(cands) == 0:
                continue
            pick = int(cands[len(cands) // 2])
            traces.append(
                {
                    "lab": str(lv),
                    "cell_id": str(cell_ids[idx_te[pick]]),
                    "true_eol": int(eol[idx_te[pick]]),
                    "true_logL": round(float(y_life[idx_te[pick]]), 4),
                    "stop_cp_idx": int(si_rep[pick]),
                    "stop_cycle": int(sc_rep[pick]),
                    "hit_natural_eol": bool(ne_rep[pick]),
                    "checkpoints": list(cfg.CHECKPOINTS),
                    "mu_life_seq": [round(float(x), 4) for x in ml_ens_te[pick]],
                    "sig_life_seq": [round(float(x), 4) for x in sl_ens_te[pick]],
                    "q_any_life": round(float(cp_ens.q_life_), 4),
                    "q_mar_life_seq": [round(float(x), 4) for x in cp_mar_life.q_by_cp_],
                    "q_bon_life_seq": [round(float(x), 4) for x in cp_bon_life.q_by_cp_],
                    "voi_score_seq": [round(float(x), 4) for x in voi_ens.score_matrix(st_ens_te[pick : pick + 1])[0]],
                }
            )

        # 3. Single-Thread CPU & GPU Latency Profiling (ms/cell)
        x_one_seq = torch.from_numpy(X_seq_n[idx_te[:1]]).float()
        x_one_tab = X_tab_n[idx_te[:1]]
        tcn_cpu = tcn.to("cpu").eval()
        sc_cpu = sc_ens.to("cpu").eval()
        try:
            torch.set_num_threads(1)
            t_s = time.perf_counter()
            for _ in range(40):
                with torch.no_grad():
                    ml_c, _, _ = tcn_cpu(x_one_seq)
                _ = lgbm.predict(x_one_tab)
                _ = voi_ens.decide_at_threshold(st_ens_te[:1], 0.38, alive[idx_te[:1]], eol[idx_te[:1]])
            cpu_1t_ms = (time.perf_counter() - t_s) / 40.0 * 1000.0
        finally:
            torch.set_num_threads(int(hw_guard._N_THREADS))

        gpu_ms = cpu_1t_ms
        if torch.cuda.is_available():
            tcn_g = tcn.to("cuda").eval()
            xg = x_one_seq.to("cuda")
            torch.cuda.synchronize()
            t_s = time.perf_counter()
            for _ in range(80):
                with torch.no_grad():
                    _ = tcn_g(xg)
            torch.cuda.synchronize()
            gpu_ms = (time.perf_counter() - t_s) / 80.0 * 1000.0

        xai_out = {
            "permutation_importance_delta_logL_mae": perm_imp,
            "representative_cell_traces": traces,
            "latency_ms_per_cell": {"cpu_1thread_end2end_ms": round(cpu_1t_ms, 3), "gpu_tcn_forward_ms": round(gpu_ms, 3)},
        }

    del tcn, lgbm, xgbm, resmlp, gru, xlstm, sc_lgb, sc_xgb, sc_tcn, sc_ens, sc_mlp, sc_gru, sc_xl
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "fold": int(fold),
        "seed": int(seed),
        "voi_weights_ens": [round(float(x), 4) for x in voi_ens.weights_],
        "voi_weights_lgb": [round(float(x), 4) for x in voi_lgb.weights_],
        "fixed": fixed_res,
        "agent": agent_res,
        "external": ext_out,
        "xai": xai_out,
    }


def aggregate_regime(
    regime_name: str,
    units: List[dict],
    folds: Sequence[int],
    n_boot: int,
    splits_arr: np.ndarray | None = None,
    groups_arr: np.ndarray | None = None,
    use_group_cluster: bool = False,
) -> dict:
    cps = cfg.CHECKPOINTS
    m_keys = (
        "mean_cycles", "logL_mae", "logL_rmse", "rul_mae_cyc", "rul_mape_pct", "soh_mae_pp",
        "joint_picp90_pct", "life_picp90_pct", "worst_lab_picp90_pct", "worst_lab_life_picp90_pct",
        "w90_joint_logL", "w90_life_logL", "winkler90_life", "inf_rate_pct",
    )

    fixed_agg: Dict[str, Dict[str, dict]] = {}
    for eng in units[0]["fixed"].keys():
        fixed_agg[eng] = {}
        for cp in cps:
            cs = str(cp)
            fixed_agg[eng][cs] = {
                k: round(float(np.mean([u["fixed"][eng][cs][k] for u in units])), 4) for k in m_keys
            }
            fixed_agg[eng][cs]["logL_mae_std"] = round(float(np.std([u["fixed"][eng][cs]["logL_mae"] for u in units])), 4)

    agent_agg: Dict[str, Dict[str, dict]] = {}
    for ak in units[0]["agent"].keys():
        agent_agg[ak] = {}
        for thr in THRESHOLDS:
            ts = str(thr)
            agent_agg[ak][ts] = {
                k: round(float(np.mean([u["agent"][ak][ts][k] for u in units])), 4) for k in m_keys
            }
            agent_agg[ak][ts]["logL_mae_std"] = round(float(np.std([u["agent"][ak][ts]["logL_mae"] for u in units])), 4)

    # Fold-averaged Pareto AUC [10..60] + Nadeau-Bengio paired fold t-tests!
    pareto_auc_summary = {}
    fold_aucs: Dict[str, List[float]] = {}
    for eng in fixed_agg.keys():
        f_vals = []
        for f in folds:
            us_f = [u for u in units if u["fold"] == f]
            pts = [(float(np.mean([u["fixed"][eng][str(c)]["mean_cycles"] for u in us_f])),
                    float(np.mean([u["fixed"][eng][str(c)]["logL_mae"] for u in us_f]))) for c in cps]
            f_vals.append(pareto_auc_cost_mae(pts, 10.0, 60.0))
        fold_aucs[f"fixed_{eng}"] = f_vals
        pareto_auc_summary[f"fixed_{eng}"] = {"mean": round(float(np.mean(f_vals)), 5), "std": round(float(np.std(f_vals)), 5)}

    for ak in ("active_lgb", "active_xgb", "active_ens", "active_ens_fittedq", "heuristic_ens"):
        f_vals = []
        for f in folds:
            us_f = [u for u in units if u["fold"] == f]
            pts = [(float(np.mean([u["agent"][ak][str(t)]["mean_cycles"] for u in us_f])),
                    float(np.mean([u["agent"][ak][str(t)]["logL_mae"] for u in us_f]))) for t in THRESHOLDS]
            f_vals.append(pareto_auc_cost_mae(pts, 10.0, 60.0))
        fold_aucs[ak] = f_vals
        pareto_auc_summary[ak] = {"mean": round(float(np.mean(f_vals)), 5), "std": round(float(np.std(f_vals)), 5)}

    nb_auc_tests = {}
    for comp_k in ("fixed_lgb", "fixed_xgb", "fixed_resmlp", "fixed_gru", "fixed_xlstm", "fixed_tcn", "fixed_ens", "heuristic_ens"):
        diffs = [fold_aucs[comp_k][i] - fold_aucs["active_ens"][i] for i in range(len(folds))]
        nb_auc_tests[f"active_ens_vs_{comp_k}"] = nadeau_bengio_ttest(diffs)
        diffs_fq = [fold_aucs[comp_k][i] - fold_aucs["active_ens_fittedq"][i] for i in range(len(folds))]
        nb_auc_tests[f"active_ens_fittedq_vs_{comp_k}"] = nadeau_bengio_ttest(diffs_fq)

    # Helper: seed-average per-cell error vector within each fold -> exact 1 entry per unique physical cell
    # (ZERO 5x repeated-seed pseudoreplication!), plus aligned cluster_ids for protocol-group bootstrap!
    def _seed_avg_cell_errors(getter) -> Tuple[np.ndarray, np.ndarray | None]:
        fold_errs = []
        fold_clusters = []
        for f in folds:
            us_f = [u for u in units if u["fold"] == f]
            if not us_f:
                continue
            mat = np.stack([np.asarray(getter(u), dtype=np.float64) for u in us_f], axis=0)  # [S, N_f]
            fold_errs.append(np.mean(mat, axis=0))
            if use_group_cluster and splits_arr is not None and groups_arr is not None:
                idx_te_f = np.where(splits_arr[f] == 3)[0]
                fold_clusters.append(groups_arr[idx_te_f])
        err_cat = np.concatenate(fold_errs) if fold_errs else np.array([], dtype=np.float64)
        cl_cat = np.concatenate(fold_clusters) if (use_group_cluster and fold_clusters) else None
        return err_cat, cl_cat

    # Strict budget-capped showdowns at <= Fixed-K=20 & <= Fixed-K=30 with B=10,000 cell/group cluster bootstrap!
    budget_showdowns = {}
    for b_label, target_b, ceil_k in (("budget_20cyc", 18.0, 20), ("budget_30cyc", 28.0, 30)):
        fixed_ceil_cyc = fixed_agg["ens"][str(ceil_k)]["mean_cycles"]
        cands_cap = [t for t in THRESHOLDS if agent_agg["active_ens"][str(t)]["mean_cycles"] <= fixed_ceil_cyc + 0.05]
        pool_t = cands_cap if cands_cap else list(THRESHOLDS)
        best_thr = min(pool_t, key=lambda t: abs(agent_agg["active_ens"][str(t)]["mean_cycles"] - target_b))
        ts = str(best_thr)
        act_pt = agent_agg["active_ens"][ts]
        tc = act_pt["mean_cycles"]

        # Also pick budget-capped operating point for FittedQStopPolicy symmetrically!
        cands_fq = [t for t in THRESHOLDS if agent_agg["active_ens_fittedq"][str(t)]["mean_cycles"] <= fixed_ceil_cyc + 0.05]
        pool_fq = cands_fq if cands_fq else list(THRESHOLDS)
        best_thr_fq = min(pool_fq, key=lambda t: abs(agent_agg["active_ens_fittedq"][str(t)]["mean_cycles"] - target_b))
        ts_fq = str(best_thr_fq)
        fq_pt = agent_agg["active_ens_fittedq"][ts_fq]

        # Cycle-matched interpolated heuristic_ens at exact tc
        pts_heur = [(agent_agg["heuristic_ens"][str(t)]["mean_cycles"], agent_agg["heuristic_ens"][str(t)]["logL_mae"]) for t in THRESHOLDS]
        heur_interp_mae = interpolate_curve(pts_heur, tc)

        comp = {
            "selected_threshold": best_thr,
            "matched_mean_cycles": tc,
            "fixed_ceil_cycles": fixed_ceil_cyc,
            "active_ens": act_pt,
            "active_ens_fittedq_selected_thr": best_thr_fq,
            "active_ens_fittedq": fq_pt,
            "active_ens_marginal_cp": agent_agg["active_ens_marginal_cp"][ts],
            "active_ens_bonf_cp": agent_agg["active_ens_bonf_cp"][ts],
            "active_ens_mondrian": agent_agg["active_ens_mondrian"][ts],
            "heuristic_ens_same_thr": agent_agg["heuristic_ens"][ts],
            "heuristic_ens_cycle_matched_logL_mae": round(heur_interp_mae, 5),
        }
        # Per-lab stopping profile at this threshold
        lab_prof = {}
        for lv in units[0]["agent"]["active_ens"][ts]["per_lab"].keys():
            lab_prof[lv] = {
                mk: round(float(np.mean([u["agent"]["active_ens"][ts]["per_lab"][lv][mk] for u in units])), 3)
                for mk in ("mean_cycles", "logL_mae", "rul_mape_pct", "joint_picp90_pct", "life_picp90_pct")
            }
        comp["per_lab_profile"] = lab_prof

        raw_pvals = {}
        raw_pvals_fq = {}
        err_act, cl_ids = _seed_avg_cell_errors(lambda u: u["agent"]["active_ens"][ts]["err_logl_vec"])
        err_fq, _ = _seed_avg_cell_errors(lambda u: u["agent"]["active_ens_fittedq"][ts_fq]["err_logl_vec"])
        comp["bootstrap_unit"] = (
            f"protocol_group_cluster (n_clusters={len(np.unique(cl_ids))}, n_cells={len(err_act)})"
            if cl_ids is not None
            else f"unique_cell_seed_avg (n_cells={len(err_act)})"
        )
        for eng in fixed_agg.keys():
            pts_m = [(fixed_agg[eng][str(c)]["mean_cycles"], fixed_agg[eng][str(c)]["logL_mae"]) for c in cps]
            im = interpolate_curve(pts_m, tc)
            inv_c = interpolate_inverse_frontier(pts_m, act_pt["logL_mae"])
            comp[f"vs_fixed_{eng}"] = {
                "interp_logL_mae": round(im, 5),
                "active_mae_gain_pct": round((im - act_pt["logL_mae"]) / max(im, 1e-6) * 100.0, 2),
                "fixed_cycles_for_equal_mae": round(inv_c, 1),
                "cycle_savings_pct": round((inv_c - tc) / max(inv_c, 1e-6) * 100.0, 2),
            }
            err_eng, _ = _seed_avg_cell_errors(lambda u: u["fixed"][eng][str(ceil_k)]["err_logl_vec"])
            raw_pvals[f"vs_fixed_{eng}_K{ceil_k}"] = paired_cluster_bootstrap_pvalue(
                err_act, err_eng, cluster_ids=cl_ids, n_boot=n_boot
            )
            raw_pvals_fq[f"vs_fixed_{eng}_K{ceil_k}"] = paired_cluster_bootstrap_pvalue(
                err_fq, err_eng, cluster_ids=cl_ids, n_boot=n_boot
            )

        comp["bootstrap_p_raw"] = {k: round(v, 6) for k, v in raw_pvals.items()}
        comp["bootstrap_p_holm"] = holm_bonferroni(raw_pvals)
        comp["fittedq_bootstrap_p_raw"] = {k: round(v, 6) for k, v in raw_pvals_fq.items()}
        comp["fittedq_bootstrap_p_holm"] = holm_bonferroni(raw_pvals_fq)

        # Nadeau-Bengio fold-corrected t-test on W90 width vs 8x Bonferroni
        w_diffs = []
        for f in folds:
            us_f = [u for u in units if u["fold"] == f]
            w_bon = float(np.mean([u["agent"]["active_ens_bonf_cp"][ts]["w90_life_logL"] for u in us_f]))
            w_any = float(np.mean([u["agent"]["active_ens"][ts]["w90_life_logL"] for u in us_f]))
            w_diffs.append(w_bon - w_any)
        comp["nb_width_vs_bonferroni"] = nadeau_bengio_ttest(w_diffs)
        budget_showdowns[b_label] = comp

    voi_w_arr = np.array([u["voi_weights_ens"] for u in units], dtype=np.float64)
    voi_names = ("sig_L", "sig_S", "epistemic_disagree", "dmu_drift", "rebound")
    voi_summary = {
        nm: {"mean": round(float(np.mean(voi_w_arr[:, i])), 4), "std": round(float(np.std(voi_w_arr[:, i])), 4)}
        for i, nm in enumerate(voi_names)
    }

    ext_agg = None
    if units[0]["external"] is not None:
        ext_agg = {}
        for mode in ("active_global_cp", "active_wcp"):
            ext_agg[mode] = {
                k: round(float(np.mean([u["external"][mode][k] for u in units])), 4)
                for k in ("mean_cycles", "logL_mae", "rul_mape_pct", "joint_picp90_pct", "life_picp90_pct", "w90_life_logL", "inf_rate_pct")
            }
            lp = {}
            for lv in units[0]["external"][mode]["per_lab"].keys():
                lp[lv] = {
                    mk: round(float(np.mean([u["external"][mode]["per_lab"][lv][mk] for u in units])), 3)
                    for mk in ("mean_cycles", "logL_mae", "rul_mape_pct", "joint_picp90_pct", "life_picp90_pct")
                }
            ext_agg[mode]["per_lab"] = lp
        if "fixed_ens_wcp" in units[0]["external"]:
            ext_agg["fixed_ens_wcp"] = {}
            for k_str in units[0]["external"]["fixed_ens_wcp"].keys():
                ext_agg["fixed_ens_wcp"][k_str] = {
                    k: round(float(np.mean([u["external"]["fixed_ens_wcp"][k_str][k] for u in units])), 4)
                    for k in ("mean_cycles", "logL_mae", "rul_mape_pct", "joint_picp90_pct", "life_picp90_pct", "w90_life_logL", "inf_rate_pct")
                }
        if "active_wcp_sweep" in units[0]["external"]:
            ext_agg["active_wcp_sweep"] = {}
            for ts in units[0]["external"]["active_wcp_sweep"].keys():
                ext_agg["active_wcp_sweep"][ts] = {
                    k: round(float(np.mean([u["external"]["active_wcp_sweep"][ts][k] for u in units])), 4)
                    for k in ("mean_cycles", "logL_mae", "rul_mape_pct", "joint_picp90_pct", "life_picp90_pct", "w90_life_logL", "inf_rate_pct")
                }
                lp_s = {}
                for lv in units[0]["external"]["active_wcp_sweep"][ts]["per_lab"].keys():
                    lp_s[lv] = {
                        mk: round(float(np.mean([u["external"]["active_wcp_sweep"][ts]["per_lab"][lv][mk] for u in units])), 3)
                        for mk in ("mean_cycles", "logL_mae", "rul_mape_pct", "joint_picp90_pct", "life_picp90_pct")
                    }
                ext_agg["active_wcp_sweep"][ts]["per_lab"] = lp_s

    xai_blocks = [u["xai"] for u in units if u["xai"] is not None]
    return {
        "regime": regime_name,
        "n_units": len(units),
        "voi_weights_summary": voi_summary,
        "pareto_auc_10_60": pareto_auc_summary,
        "nb_pareto_auc_tests": nb_auc_tests,
        "fixed_baselines": fixed_agg,
        "agent_sweep": agent_agg,
        "budget_showdowns": budget_showdowns,
        "external_zero_contact": ext_agg,
        "xai_and_latency": xai_blocks[0] if xai_blocks else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 4 Full 5x5 Benchmark for idea009 (ActiveBatt-Agent).")
    parser.add_argument("--cache", type=str, default=str(cfg.CACHE_DIR / "cache_009_activebatt.npz"))
    parser.add_argument("--out-dir", type=str, default=str(cfg.RESULTS_DIR))
    parser.add_argument("--drive-backup-dir", type=str, default=None)
    parser.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--seeds", type=int, nargs="+", default=list(cfg.SEEDS))
    parser.add_argument("--regimes", type=str, nargs="+", choices=["cv_7lab", "group_5lab"], default=["cv_7lab", "group_5lab"])
    parser.add_argument("--epochs", type=int, default=75)
    parser.add_argument("--n-boot", type=int, default=10000)
    parser.add_argument("--skip-aggregate", action="store_true", help="Shard mode: only compute & save units to ledger.")
    parser.add_argument("--run-llm-ablation", action="store_true", help="Run optional 4-bit Qwen2.5-7B zero-shot meta ablation on 6 external labs.")
    parser.add_argument("--allow-llm-fallback", action="store_true", help="Allow CPU fallback if CUDA/LLM unavailable.")
    args = parser.parse_args()

    if args.run_llm_ablation and not args.allow_llm_fallback and not torch.cuda.is_available():
        parser.error("Live 4-bit inference requires CUDA. Omit --run-llm-ablation for replay.")
    t0 = time.monotonic()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    drive_dir = Path(args.drive_backup_dir) if args.drive_backup_dir else None
    ledger = AtomicCheckpointLedger(out_dir / "ledger_stage4.json")

    d = dict(np.load(args.cache, allow_pickle=True))
    X_seq = d["int_X_seq"]
    X_tab = extract_causal_checkpoint_features(X_seq, d["int_cyc_valid"], d["int_m_t_seq"], cfg.CHECKPOINTS)
    ext_data = {
        "X_seq": d["ext_X_seq"],
        "X_tab": extract_causal_checkpoint_features(d["ext_X_seq"], d["ext_cyc_valid"], d["ext_m_t_seq"], cfg.CHECKPOINTS),
        "y_life": d["ext_y_life"],
        "eol": d["ext_eol_cycle"],
        "y_soh": d["ext_y_soh_fut"],
        "m_soh": d["ext_m_soh_fut"],
        "alive": d["ext_alive_mask"],
        "labs": d["ext_lab"],
    }

    full_regimes = [
        ("cv_7lab", False, d["int_splits_cv"], ext_data),
        ("group_5lab", True, d["int_splits_group"], None),
    ]
    regimes_spec = [r for r in full_regimes if r[0] in args.regimes]
    all_units: Dict[str, List[dict]] = {"cv_7lab": [], "group_5lab": []}
    total_jobs = len(regimes_spec) * len(args.folds) * len(args.seeds)
    done_jobs = 0

    for rname, use_grp, splits_arr, ext_d in regimes_spec:
        for f in args.folds:
            for s in args.seeds:
                key = f"{rname}_f{f}_s{s}"
                if ledger.is_done(key):
                    unit = ledger.get(key)
                    done_jobs += 1
                    print(f"[{done_jobs:02d}/{total_jobs}] RESUMED {key}", flush=True)
                else:
                    tu = time.monotonic()
                    do_xai = (rname == "cv_7lab" and f == 0 and s == cfg.SEEDS[0])
                    unit = run_single_unit(
                        rname, use_grp, f, s, X_seq, X_tab, d["int_y_life"], d["int_eol_cycle"],
                        d["int_y_soh_fut"], d["int_m_soh_fut"], d["int_alive_mask"], d["int_lab"],
                        d["int_group"], d["int_cell_id"], splits_arr, args.epochs, ext_data=ext_d,
                        do_xai_and_latency=do_xai,
                    )
                    ledger.mark_done(key, unit)
                    mirror_to_drive(ledger.path, drive_dir)
                    done_jobs += 1
                    print(f"[{done_jobs:02d}/{total_jobs}] FINISHED {key} in {time.monotonic()-tu:.1f}s (RAM={GUARD.peak_sys_ram_pct}%, VRAM={GUARD.peak_gpu_vram_pct}%)", flush=True)
                all_units[rname].append(unit)

    if args.skip_aggregate:
        print(f"SHARD COMPLETE ({done_jobs}/{total_jobs}) -> {ledger.path}", flush=True)
        return

    GUARD.check("pre_aggregate")
    cv_agg = aggregate_regime(
        "7Lab_Exchangeable_CV", all_units["cv_7lab"], args.folds, args.n_boot,
        splits_arr=d["int_splits_cv"], groups_arr=d["int_group"], use_group_cluster=False,
    ) if all_units["cv_7lab"] else None
    grp_agg = aggregate_regime(
        "5Lab_Protocol_GroupKFold", all_units["group_5lab"], args.folds, args.n_boot,
        splits_arr=d["int_splits_group"], groups_arr=d["int_group"], use_group_cluster=True,
    ) if all_units["group_5lab"] else None

    # Save minimal external cohort fingerprints & sweep summary, then FREE all_units + ledger RAM before 4-bit LLM!
    ext_sweep_agg = cv_agg["external_zero_contact"]["active_wcp_sweep"] if (cv_agg and cv_agg.get("external_zero_contact")) else None
    by_lab_cp10 = {}
    ext_lab_counts = {}
    for ext_lab in cfg.EXTERNAL_LABS:
        m = ext_data["labs"] == ext_lab
        if np.any(m):
            by_lab_cp10[ext_lab] = ext_data["X_tab"][m, 0, :].copy()
            ext_lab_counts[ext_lab] = int(np.sum(m))

    del all_units, ledger, X_seq, X_tab, ext_data, d
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    llm_ablation = None
    if args.run_llm_ablation and ext_sweep_agg is not None:
        print("Running optional local 4-bit Qwen2.5-7B zero-shot cohort meta-strategist ablation (6 external labs)...", flush=True)
        llm_recs = recommend_thresholds_batch_local_4bit_llm(
            by_lab_cp10,
            thresholds_grid=THRESHOLDS,
            default_thr=0.38,
            fail_on_error=not args.allow_llm_fallback,
        )
        eval_vs_fixed = {}
        tot_n = 0
        llm_cyc_sum, llm_mae_sum, fix_cyc_sum, fix_mae_sum, matched_mae_sum = 0.0, 0.0, 0.0, 0.0, 0.0
        for ext_lab, meta in llm_recs.items():
            thr_s = str(meta["snapped_threshold"])
            n_lab = ext_lab_counts[ext_lab]
            tot_n += n_lab
            l_rec = ext_sweep_agg[thr_s]["per_lab"][ext_lab]
            f_rec = ext_sweep_agg["0.38"]["per_lab"][ext_lab]
            llm_cyc_sum += n_lab * l_rec["mean_cycles"]
            llm_mae_sum += n_lab * l_rec["logL_mae"]
            fix_cyc_sum += n_lab * f_rec["mean_cycles"]
            fix_mae_sum += n_lab * f_rec["logL_mae"]
            eval_vs_fixed[ext_lab] = {
                "n_cells": n_lab,
                "llm_snapped_thr": meta["snapped_threshold"],
                "llm_mean_cycles": round(l_rec["mean_cycles"], 3),
                "llm_logL_mae": round(l_rec["logL_mae"], 4),
                "llm_life_picp90_pct": round(l_rec["life_picp90_pct"], 2),
                "fixed038_mean_cycles": round(f_rec["mean_cycles"], 3),
                "fixed038_logL_mae": round(f_rec["logL_mae"], 4),
                "fixed038_life_picp90_pct": round(f_rec["life_picp90_pct"], 2),
                "delta_mae_llm_minus_fixed038": round(l_rec["logL_mae"] - f_rec["logL_mae"], 4),
                "delta_cycles_llm_minus_fixed038": round(l_rec["mean_cycles"] - f_rec["mean_cycles"], 3),
            }
            print(
                f"  [4-bit LLM Meta] {ext_lab}: thr={thr_s} ({meta.get('mode')}) | "
                f"LLM MAE={l_rec['logL_mae']:.4f}@{l_rec['mean_cycles']:.1f}c vs "
                f"Fixed038 MAE={f_rec['logL_mae']:.4f}@{f_rec['mean_cycles']:.1f}c",
                flush=True,
            )
        llm_cyc_overall = llm_cyc_sum / max(tot_n, 1)
        llm_mae_overall = llm_mae_sum / max(tot_n, 1)
        fix_cyc_overall = fix_cyc_sum / max(tot_n, 1)
        fix_mae_overall = fix_mae_sum / max(tot_n, 1)
        # Non-tautological Pareto test: compare heterogeneous LLM per-lab routing against the
        # UNIFORM-threshold overall 6-lab policy curve interpolated at the exact same overall cycle budget!
        pts_uniform_overall = [(ext_sweep_agg[str(t)]["mean_cycles"], ext_sweep_agg[str(t)]["logL_mae"]) for t in THRESHOLDS]
        uniform_matched_mae = interpolate_curve(pts_uniform_overall, llm_cyc_overall)
        llm_ablation = {
            "per_lab_recommendations": llm_recs,
            "quantitative_comparison": eval_vs_fixed,
            "weighted_overall": {
                "llm_mean_cycles": round(llm_cyc_overall, 3),
                "llm_logL_mae": round(llm_mae_overall, 4),
                "fixed038_mean_cycles": round(fix_cyc_overall, 3),
                "fixed038_logL_mae": round(fix_mae_overall, 4),
                "uniform_policy_cycle_matched_mae": round(uniform_matched_mae, 4),
                "delta_mae_llm_minus_fixed038": round(llm_mae_overall - fix_mae_overall, 4),
                "delta_mae_llm_minus_uniform_cycle_matched": round(llm_mae_overall - uniform_matched_mae, 4),
                "delta_cycles_llm_minus_fixed038": round(llm_cyc_overall - fix_cyc_overall, 3),
            },
        }

    summary = {
        "idea_id": "idea009",
        "slug": "ActiveBatt-Agent",
        "stage": "stage4_full_benchmark",
        "folds": list(args.folds),
        "seeds": list(args.seeds),
        "n_boot": int(args.n_boot),
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "elapsed_sec": round(time.monotonic() - t0, 2),
        "hw_guard": GUARD.summary_dict(),
        "cv_7lab": cv_agg,
        "group_5lab": grp_agg,
        "llm_meta_ablation": llm_ablation,
    }
    out_path = out_dir / "stage4_full_results.json"
    out_path.write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    mirror_to_drive(out_path, drive_dir)
    print(f"STAGE 4 COMPLETE in {summary['elapsed_sec']}s! Saved strict RFC 8259 JSON to {out_path}", flush=True)


if __name__ == "__main__":
    main()
