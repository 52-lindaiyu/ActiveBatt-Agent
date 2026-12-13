#!/usr/bin/env python3
"""Evaluate frozen policies, uncertainty intervals and ablations.

Runs locally on GPU/CPU with <88% RAM/VRAM watchdog (hw_guard) across all 50 canonical units
(5 folds x 5 seeds x 2 regimes) using the strictly causal cache_009_activebatt.npz.

The result keys correspond to the following analyses.
  - X03: Strictly frozen I_dev-selected budget operating points (zero outer_test contact)
  - X04: Complete FittedQ evaluation (CV, GroupKFold, 6 External Zero-Contact labs, all calibrators, latency)
  - X05: Policy-Specific Stopped-Score CP + Dedicated Fixed-K Single-Checkpoint Split-CP baselines
  - X06: Common-horizon / common-observable SOH parity + Natural-EOL vs Predictive-Stop stratification
  - X07: Exact RBF-WCP mass (sum(w)<9) vs ESS (N_eff<9) abstention decomposition + accepted vs full-cohort coverage
  - X08: Exact paired bootstrap 95% effect-difference CIs + 7-family Holm-adjusted nAUC p-values
  - X09: Targeted component ablations (FittedQ -dw/-dOOD/-both, Matched-Distribution Random Stopping, Fusion Weights, Prop 1 Raw-vs-Invariant)
  - X10: Real timestamp channel-hours (mean/P50/P90/P95) + Full End-to-End FittedQ single-thread CPU latency breakdown (mean/P50/P95)
  - X11: Multi-fold x multi-seed (25 CV units) global + within-dataset conditional tabular XAI + sequence-branch XAI
  - X12: Complete LLM ablation joint & life PICP90 (accepted + full-cohort) + paired bootstrap 95% CI

Output: data/results_009/stage6_revision_experiments.json (strict RFC 8259)
"""
from __future__ import annotations

import sys
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))
if str(CODE_DIR / "src") not in sys.path:
    sys.path.insert(0, str(CODE_DIR / "src"))
if str(CODE_DIR / "scripts") not in sys.path:
    sys.path.insert(0, str(CODE_DIR / "scripts"))

import hw_guard  # MUST import before numpy/torch!

GUARD = hw_guard.GLOBAL_HW_GUARD

import argparse
import gc
import json
import math
import os
import platform
import time
import warnings
from typing import Dict, List, Optional, Sequence, Tuple

warnings.filterwarnings("ignore", message="X does not have valid feature names")

import lightgbm as lgb
import numpy as np
import psutil
import torch
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from src import activebatt_config as cfg
from src.llm_meta_strategist import ablation_inputs
from src.agent import (
    FittedQStopPolicy,
    SimplexVoIStopPolicy,
    build_agent_state_matrix,
    fit_train_fingerprint_stats,
)
from src.conformal import (
    AnytimeValidSeqCP,
    BonferroniSeqCP,
    MarginalSplitCP,
    compute_joint_checkpoint_scores,
    finite_sample_quantile,
    weighted_conformal_quantile,
)
from src.features import SafeStandardizer, extract_causal_checkpoint_features
from src.models import (
    LightGBMCheckpointForecaster,
    fit_detached_neural_scale,
    predict_causal_moderntcn,
    predict_detached_scale,
    train_causal_moderntcn,
)
from step3_full_benchmark import (
    THRESHOLDS,
    holm_bonferroni,
    interpolate_curve,
    interpolate_inverse_frontier,
    nadeau_bengio_ttest,
    pareto_auc_cost_mae,
)

FQ_LAMBDAS_FINE: Tuple[float, ...] = (
    0.01, 0.02, 0.04, 0.06, 0.09, 0.12, 0.16, 0.20, 0.25, 0.32, 0.38, 0.48, 0.58, 0.72, 0.90, 1.15, 1.40,
)
FQ_LAMBDAS_9: Tuple[float, ...] = (0.01, 0.04, 0.09, 0.16, 0.25, 0.38, 0.58, 0.90, 1.40)
SV_THRS_FINE: Tuple[float, ...] = (
    0.12, 0.16, 0.20, 0.24, 0.28, 0.32, 0.36, 0.40, 0.45, 0.50, 0.55, 0.62, 0.70, 0.80, 0.90, 1.05, 1.25,
)



def paired_bootstrap_ci_and_p(
    err_a: np.ndarray,
    err_b: np.ndarray,
    cluster_ids: np.ndarray | None = None,
    n_boot: int = 10000,
    seed: int = 2026,
) -> Dict[str, float]:
    """Paired two-sided bootstrap p-value (Phipson-Smyth +1 floor) AND 95% percentile CI on mean(err_a - err_b)."""
    diff = np.asarray(err_a, dtype=np.float64) - np.asarray(err_b, dtype=np.float64)
    n = len(diff)
    obs = float(np.mean(diff))
    if n < 3:
        return {"mean_diff": round(obs, 5), "ci95_lo": round(obs, 5), "ci95_hi": round(obs, 5), "p_value": 1.0}
    rng = np.random.default_rng(seed)
    means_all = np.empty(n_boot, dtype=np.float64)
    if cluster_ids is not None:
        _, inv = np.unique(cluster_ids, return_inverse=True)
        n_c = int(inv.max()) + 1
        c_sums = np.bincount(inv, weights=diff, minlength=n_c).astype(np.float64)
        c_cnts = np.bincount(inv, minlength=n_c).astype(np.float64)
        pos = 0
        while pos < n_boot:
            b = min(2000, n_boot - pos)
            idx = rng.integers(0, n_c, size=(b, n_c))
            means_all[pos : pos + b] = np.sum(c_sums[idx], axis=1) / np.maximum(np.sum(c_cnts[idx], axis=1), 1.0)
            pos += b
    else:
        pos = 0
        while pos < n_boot:
            b = min(2000, n_boot - pos)
            idx = rng.integers(0, n, size=(b, n))
            means_all[pos : pos + b] = np.mean(diff[idx], axis=1)
            pos += b

    p_lo = float(np.sum(means_all <= 0.0) + 1) / float(n_boot + 1)
    p_hi = float(np.sum(means_all >= 0.0) + 1) / float(n_boot + 1)
    p_val = min(1.0, 2.0 * min(p_lo, p_hi))
    lo, hi = np.percentile(means_all, [2.5, 97.5])
    return {
        "mean_diff": round(obs, 5),
        "ci95_lo": round(float(lo), 5),
        "ci95_hi": round(float(hi), 5),
        "p_value": round(p_val, 6),
    }


def policy_specific_stopped_cp(
    y_life_cal: np.ndarray,
    mu_l_cal: np.ndarray,
    sig_l_cal: np.ndarray,
    y_soh_cal: np.ndarray,
    mu_s_cal: np.ndarray,
    sig_s_cal: np.ndarray,
    m_soh_cal: np.ndarray,
    alive_cal: np.ndarray,
    stop_idx_cal: np.ndarray,
    hit_nat_cal: np.ndarray,
    alpha: float = 0.10,
    sigma_floor: float = 1e-3,
) -> Tuple[float, float]:
    """X05 Direct Baseline: Policy-Specific Stopped-Score Split Conformal Prediction.
    Applies a frozen dev-fitted stopping map tau to independent cal_cp cells and calibrates
    standard finite-sample split conformal quantiles strictly on the stopped-horizon scores
    (natural-EOL cells incur exact score 0.0). Valid for that single frozen policy under exchangeability."""
    n = len(y_life_cal)
    rows = np.arange(n)
    ml = mu_l_cal[rows, stop_idx_cal]
    sl = sig_l_cal[rows, stop_idx_cal]
    ms = mu_s_cal[rows, stop_idx_cal]
    ss = sig_s_cal[rows, stop_idx_cal]
    ys = y_soh_cal[rows, stop_idx_cal]
    msoh = m_soh_cal[rows, stop_idx_cal]

    sL = np.where(hit_nat_cal, 0.0, np.abs(y_life_cal - ml) / np.maximum(sl, sigma_floor))
    sS = np.where((~hit_nat_cal) & (msoh > 0.5), np.abs(ys - ms) / np.maximum(ss, sigma_floor), 0.0)
    sJ = np.maximum(sL, sS)
    return finite_sample_quantile(sJ, alpha), finite_sample_quantile(sL, alpha)


def wcp_detailed_thresholds(
    cp_obj: AnytimeValidSeqCP,
    query_fps: np.ndarray,
    bandwidth: float = 2.5,
    n_eff_min: float = 9.0,
) -> Dict[str, np.ndarray]:
    """X07 Exact RBF-WCP decomposition separating weight-mass failure (sum(w) < 9.0 with w_test=1)
    from ESS-only failure (sum(w) >= 9.0 but N_eff < 9.0)."""
    assert cp_obj.cal_sup_scores_ is not None and cp_obj.cal_life_sup_scores_ is not None
    assert cp_obj.cal_fingerprints_ is not None
    n_q = len(query_fps)
    q_j = np.full(n_q, math.inf, dtype=np.float64)
    q_l = np.full(n_q, math.inf, dtype=np.float64)
    n_effs = np.zeros(n_q, dtype=np.float64)
    w_sums = np.zeros(n_q, dtype=np.float64)
    mass_fail = np.zeros(n_q, dtype=bool)
    ess_only_fail = np.zeros(n_q, dtype=bool)
    min_mass_req = (1.0 - cp_obj.alpha) / cp_obj.alpha  # 9.0 at alpha=0.10

    for k in range(n_q):
        diffs = cp_obj.cal_fingerprints_ - query_fps[k][None, :]
        d2 = np.mean(diffs * diffs, axis=1)
        w = np.exp(-0.5 * d2 / max(bandwidth * bandwidth, 1e-6))
        ws = float(np.sum(w))
        wsq = float(np.sum(w * w))
        neff = (ws * ws) / max(wsq, 1e-12) if ws > 0.0 else 0.0
        w_sums[k] = ws
        n_effs[k] = neff
        # Check exact Tibshirani finite-quantile condition first (with test_weight = 1.0 at +inf)
        if ws < min_mass_req - 1e-12:
            mass_fail[k] = True
            continue
        if neff < n_eff_min:
            ess_only_fail[k] = True
            continue
        q_j[k] = weighted_conformal_quantile(cp_obj.cal_sup_scores_, w, test_weight=1.0, alpha=cp_obj.alpha)
        q_l[k] = weighted_conformal_quantile(cp_obj.cal_life_sup_scores_, w, test_weight=1.0, alpha=cp_obj.alpha)
        if not math.isfinite(q_j[k]):
            mass_fail[k] = True

    return {
        "q_joint": q_j,
        "q_life": q_l,
        "n_eff": n_effs,
        "w_sum": w_sums,
        "mass_fail": mass_fail,
        "ess_only_fail": ess_only_fail,
        "abstained": ~np.isfinite(q_j),
    }


def compute_channel_hours(cyc_dur_hr: np.ndarray, stop_cyc: np.ndarray) -> np.ndarray:
    """Compute exact cumulative testing hours per cell from real timestamps up to min(stop_cyc, T_MAX)."""
    n = len(stop_cyc)
    hrs = np.zeros(n, dtype=np.float64)
    for i in range(n):
        c = int(min(max(stop_cyc[i], 1), cyc_dur_hr.shape[1]))
        hrs[i] = float(np.sum(cyc_dur_hr[i, :c]))
    return hrs


def eval_detailed(
    y_life: np.ndarray,
    eol: np.ndarray,
    y_soh: np.ndarray,
    m_soh: np.ndarray,
    labs: np.ndarray,
    cyc_dur_hr: np.ndarray,
    mu_l: np.ndarray,
    sig_l: np.ndarray,
    mu_s: np.ndarray,
    sig_s: np.ndarray,
    stop_idx: np.ndarray,
    stop_cyc: np.ndarray,
    hit_nat_eol: np.ndarray,
    q_joint: np.ndarray,
    q_life: np.ndarray,
    common_accepted_mask: np.ndarray | None = None,
) -> Dict[str, object]:
    """Full stratified evaluator reporting:
      - Full cohort metrics + predictive-stop-only metrics (X06)
      - Accepted-set conditional coverage vs full-cohort coverage (X07)
      - SOH valid counts & target-horizon mean (X06)
      - Real timestamp channel-hours mean/P50/P90/P95 (X10)
    """
    n = len(y_life)
    rows = np.arange(n)
    ml = mu_l[rows, stop_idx]
    sl = sig_l[rows, stop_idx]
    ms = mu_s[rows, stop_idx]
    ss = sig_s[rows, stop_idx]
    ys = y_soh[rows, stop_idx]
    msoh = m_soh[rows, stop_idx]

    err_l = np.where(hit_nat_eol, 0.0, np.abs(y_life - ml))
    pred_eol = np.clip(np.expm1(ml), 1.0, 20000.0)
    life_norm_rul_err = np.where(hit_nat_eol, 0.0, np.abs(eol.astype(np.float64) - pred_eol) / np.maximum(eol.astype(np.float64), 1.0))

    soh_m = (~hit_nat_eol) & (msoh > 0.5)
    err_soh = np.abs(ys[soh_m] - ms[soh_m]) if soh_m.any() else np.array([0.0])
    mean_soh_target_cyc = float(np.mean(stop_cyc[soh_m] + cfg.SOH_HORIZON)) if soh_m.any() else 0.0

    sL = np.abs(y_life - ml) / np.maximum(sl, 1e-3)
    sS = np.where(msoh > 0.5, np.abs(ys - ms) / np.maximum(ss, 1e-3), 0.0)
    sJ = np.maximum(sL, sS)

    fin_j = np.isfinite(q_joint)
    fin_l = np.isfinite(q_life)
    acc_j = hit_nat_eol | fin_j
    acc_l = hit_nat_eol | fin_l
    pred_m = ~hit_nat_eol
    pred_acc_j = pred_m & fin_j
    pred_acc_l = pred_m & fin_l

    cov_j_full = np.where(hit_nat_eol, True, np.where(fin_j, sJ <= q_joint, True))
    cov_l_full = np.where(hit_nat_eol, True, np.where(fin_l, sL <= q_life, True))
    cov_j_acc = cov_j_full[acc_j]
    cov_l_acc = cov_l_full[acc_l]

    half_l = np.where(hit_nat_eol, 0.0, np.where(fin_l, q_life * sl, np.nan))
    w_l = 2.0 * half_l
    alpha = 0.10
    miss_l = np.maximum(0.0, err_l - np.nan_to_num(half_l, nan=0.0))
    winkler_l = np.where(hit_nat_eol, 0.0, np.where(fin_l, w_l + (2.0 / alpha) * miss_l, np.nan))

    hrs = compute_channel_hours(cyc_dur_hr, stop_cyc)

    # Worst-lab coverage
    worst_j, worst_l = 100.0, 100.0
    per_lab = {}
    for lv in np.unique(labs):
        lm = labs == lv
        cj = float(np.mean(cov_j_full[lm])) * 100.0
        cl = float(np.mean(cov_l_full[lm])) * 100.0
        lm_acc = lm & acc_j
        cj_a = float(np.mean(cov_j_full[lm_acc])) * 100.0 if lm_acc.any() else 0.0
        cl_a = float(np.mean(cov_l_full[lm & acc_l])) * 100.0 if (lm & acc_l).any() else 0.0
        worst_j = min(worst_j, cj)
        worst_l = min(worst_l, cl)
        per_lab[str(lv)] = {
            "n": int(lm.sum()),
            "n_accepted": int(lm_acc.sum()),
            "abstention_pct": round(float(np.mean((~hit_nat_eol[lm]) & (~fin_j[lm]))) * 100.0, 2),
            "mean_cycles": round(float(np.mean(stop_cyc[lm])), 2),
            "mean_hours": round(float(np.mean(hrs[lm])), 2),
            "logL_mae": round(float(np.mean(err_l[lm])), 4),
            "life_norm_rul_err_pct": round(float(np.mean(life_norm_rul_err[lm])) * 100.0, 2),
            "joint_picp90_full_pct": round(cj, 2),
            "life_picp90_full_pct": round(cl, 2),
            "joint_picp90_acc_pct": round(cj_a, 2),
            "life_picp90_acc_pct": round(cl_a, 2),
        }

    # Common-accepted-set Winkler90 if mask passed
    common_wk = None
    if common_accepted_mask is not None:
        cm = common_accepted_mask & np.isfinite(winkler_l)
        common_wk = round(float(np.mean(winkler_l[cm])), 4) if cm.any() else None

    return {
        "n_total": int(n),
        "n_predictive": int(pred_m.sum()),
        "n_nat_eol": int(hit_nat_eol.sum()),
        "nat_eol_pct": round(float(np.mean(hit_nat_eol)) * 100.0, 2),
        "mean_cycles": round(float(np.mean(stop_cyc)), 3),
        "p50_cycles": round(float(np.percentile(stop_cyc, 50)), 1),
        "p90_cycles": round(float(np.percentile(stop_cyc, 90)), 1),
        "p95_cycles": round(float(np.percentile(stop_cyc, 95)), 1),
        "mean_hours": round(float(np.mean(hrs)), 3),
        "p50_hours": round(float(np.percentile(hrs, 50)), 2),
        "p90_hours": round(float(np.percentile(hrs, 90)), 2),
        "p95_hours": round(float(np.percentile(hrs, 95)), 2),
        "logL_mae": round(float(np.mean(err_l)), 5),
        "life_norm_rul_err_pct": round(float(np.mean(life_norm_rul_err)) * 100.0, 2),
        "soh_mae_pp": round(float(np.mean(err_soh)), 3),
        "soh_valid_n": int(soh_m.sum()),
        "soh_valid_pct": round(float(np.mean(soh_m)) * 100.0, 2),
        "mean_soh_target_cyc": round(mean_soh_target_cyc, 2),
        # Predictive-stop-only metrics (X06)
        "pred_only_logL_mae": round(float(np.mean(err_l[pred_m])), 5) if pred_m.any() else 0.0,
        "pred_only_life_norm_rul_err_pct": round(float(np.mean(life_norm_rul_err[pred_m])) * 100.0, 2) if pred_m.any() else 0.0,
        "pred_only_joint_picp90_pct": round(float(np.mean(cov_j_full[pred_m])) * 100.0, 2) if pred_m.any() else 0.0,
        "pred_only_life_picp90_pct": round(float(np.mean(cov_l_full[pred_m])) * 100.0, 2) if pred_m.any() else 0.0,
        "pred_only_w90_life": round(float(np.mean(w_l[pred_acc_l])), 4) if pred_acc_l.any() else 0.0,
        "pred_only_winkler90": round(float(np.mean(winkler_l[pred_acc_l])), 4) if pred_acc_l.any() else 0.0,
        # Coverage & width (full vs accepted — X07)
        "joint_picp90_pct": round(float(np.mean(cov_j_full)) * 100.0, 2),
        "life_picp90_pct": round(float(np.mean(cov_l_full)) * 100.0, 2),
        "joint_picp90_acc_pct": round(float(np.mean(cov_j_acc)) * 100.0, 2) if len(cov_j_acc) else 0.0,
        "life_picp90_acc_pct": round(float(np.mean(cov_l_acc)) * 100.0, 2) if len(cov_l_acc) else 0.0,
        "worst_lab_picp90_pct": round(worst_j, 2),
        "worst_lab_life_picp90_pct": round(worst_l, 2),
        "w90_life_logL": round(float(np.mean(w_l[np.isfinite(w_l)])) if np.isfinite(w_l).any() else 0.0, 4),
        "winkler90_life": round(float(np.mean(winkler_l[np.isfinite(winkler_l)])) if np.isfinite(winkler_l).any() else 0.0, 4),
        "common_accepted_winkler90": common_wk,
        "inf_rate_pct": round(float(np.mean((~hit_nat_eol) & (~fin_j))) * 100.0, 2),
        "n_accepted": int(acc_j.sum()),
        "per_lab": per_lab,
        "err_logl_vec": err_l,
        "stop_cyc_vec": stop_cyc,
        "hrs_vec": hrs,
    }


def select_frozen_dev_fittedq(
    st_dev: np.ndarray,
    y_life_dev: np.ndarray,
    eol_dev: np.ndarray,
    ml_dev: np.ndarray,
    sl_dev: np.ndarray,
    y_soh_dev: np.ndarray,
    ms_dev: np.ndarray,
    ss_dev: np.ndarray,
    m_soh_dev: np.ndarray,
    alive_dev: np.ndarray,
    l_sd: float,
    s_sd: float,
    budget_cap: float,
    keep_cols: Sequence[int] | None = None,
) -> Tuple[float, FittedQStopPolicy, float]:
    """X03: Strictly select lambda_cost on I_dev OOF predictions (ZERO outer_test or cal_cp contact!).
    Picks the candidate with dev mean_cycles <= budget_cap closest to budget_cap."""
    s_use = st_dev[:, :, list(keep_cols)] if keep_cols is not None else st_dev
    best_under = None
    best_any = None
    for lam in FQ_LAMBDAS_FINE:
        pol = FittedQStopPolicy(lambda_cost=lam, ridge_alpha=40.0, enable_escalate=False).fit(
            s_use, y_life_dev, eol_dev, ml_dev, sl_dev, y_soh_dev, ms_dev, ss_dev, m_soh_dev, alive_dev, l_sd, s_sd,
        )
        _, sc_d, _, _ = pol.decide(s_use, alive_dev, eol_dev)
        mc = float(np.mean(sc_d))
        if best_any is None or abs(mc - budget_cap) < abs(best_any[2] - budget_cap):
            best_any = (lam, pol, mc)
        if mc <= budget_cap:
            if best_under is None or mc > best_under[2]:
                best_under = (lam, pol, mc)
    chosen = best_under if best_under is not None else best_any
    assert chosen is not None
    return chosen


def select_frozen_dev_simplex(
    voi_pol: SimplexVoIStopPolicy,
    st_dev: np.ndarray,
    alive_dev: np.ndarray,
    eol_dev: np.ndarray,
    budget_cap: float,
) -> Tuple[float, float]:
    """X03: Strictly select SimplexVoI threshold on I_dev OOF predictions (ZERO test contact!)."""
    best_under = None
    best_any = None
    for thr in SV_THRS_FINE:
        _, sc_d, _ = voi_pol.decide_at_threshold(st_dev, thr, alive_dev, eol_dev)
        mc = float(np.mean(sc_d))
        if best_any is None or abs(mc - budget_cap) < abs(best_any[1] - budget_cap):
            best_any = (thr, mc)
        if mc <= budget_cap:
            if best_under is None or mc > best_under[1]:
                best_under = (thr, mc)
    chosen = best_under if best_under is not None else best_any
    assert chosen is not None
    return chosen


def dual_engine_oof(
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
    epochs_oof: int = 60,
) -> Dict[str, np.ndarray]:
    n_dev = len(idx_dev)
    M = len(cfg.CHECKPOINTS)
    out = {k: np.zeros((n_dev, M), dtype=np.float32) for k in ("ml_lgb", "ms_lgb", "ml_tcn", "ms_tcn")}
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

        tcn_k, st_k = train_causal_moderntcn(
            X_seq_n[g_tr], y_life[g_tr], y_soh[g_tr], m_soh[g_tr], alive[g_tr],
            X_seq_n[g_va], y_life[g_va], y_soh[g_va], m_soh[g_va], alive[g_va],
            seed=seed + 31 * k, epochs=epochs_oof,
        )
        out["ml_tcn"][va_r], out["ms_tcn"][va_r], _ = predict_causal_moderntcn(tcn_k, st_k, X_seq_n[g_va])
        del lgb_k, tcn_k
    return out


def run_prop1_raw_ablation(d: dict) -> Dict[str, object]:
    """X09 Representation Ablation (5-fold CV, seed=42):
    Compare Proposition 1 scale/affine-invariant features vs unnormalized dimensional features
    (multiplying q_rel back by q_nom and affine voltage back to physical V window [v_lo, v_hi])
    on BOTH internal CV and external 6-lab zero-contact transfer."""
    X_seq_inv = d["int_X_seq"]
    X_tab_inv = extract_causal_checkpoint_features(X_seq_inv, d["int_cyc_valid"], d["int_m_t_seq"], cfg.CHECKPOINTS)
    ext_seq_inv = d["ext_X_seq"]
    ext_tab_inv = extract_causal_checkpoint_features(ext_seq_inv, d["ext_cyc_valid"], d["ext_m_t_seq"], cfg.CHECKPOINTS)

    def make_raw_dimensional(X_seq: np.ndarray, q_nom: np.ndarray, v_lo: np.ndarray, v_hi: np.ndarray) -> np.ndarray:
        Xr = X_seq.copy().astype(np.float32)
        qn = q_nom[:, None].astype(np.float32)
        vspan = np.maximum(v_hi - v_lo, 0.1)[:, None].astype(np.float32)
        vl = v_lo[:, None].astype(np.float32)
        # Re-dimensionalize capacity channels (0..3 -> Ah) and voltage channels (5..12 -> V)
        Xr[:, :, 0] = Xr[:, :, 0] * qn
        Xr[:, :, 1] = Xr[:, :, 1] * qn
        Xr[:, :, 2] = Xr[:, :, 2] * qn
        Xr[:, :, 3] = Xr[:, :, 3] * qn
        for ch in (5, 7, 8, 9):
            Xr[:, :, ch] = vl + Xr[:, :, ch] * vspan
        for ch in (6, 10, 11, 12):
            Xr[:, :, ch] = Xr[:, :, ch] * vspan
        Xr[:, :, 13] = Xr[:, :, 13] * qn  # raw discharge current in A instead of C-rate
        return Xr

    X_seq_raw = make_raw_dimensional(X_seq_inv, d["int_q_nom"], d["int_v_lo_spec"], d["int_v_hi_spec"])
    X_tab_raw = extract_causal_checkpoint_features(X_seq_raw, d["int_cyc_valid"], d["int_m_t_seq"], cfg.CHECKPOINTS)
    ext_seq_raw = make_raw_dimensional(ext_seq_inv, d["ext_q_nom"], d["ext_v_lo_spec"], d["ext_v_hi_spec"])
    ext_tab_raw = extract_causal_checkpoint_features(ext_seq_raw, d["ext_cyc_valid"], d["ext_m_t_seq"], cfg.CHECKPOINTS)

    splits = d["int_splits_cv"]
    y_life, y_soh, m_soh, alive = d["int_y_life"], d["int_y_soh_fut"], d["int_m_soh_fut"], d["int_alive_mask"]
    ey_life, e_labs = d["ext_y_life"], d["ext_lab"]

    res_out = {}
    for tag, xs_in, xt_in, xs_ex, xt_ex in (
        ("prop1_invariant", X_seq_inv, X_tab_inv, ext_seq_inv, ext_tab_inv),
        ("raw_dimensional", X_seq_raw, X_tab_raw, ext_seq_raw, ext_tab_raw),
    ):
        cv_k20, ext_k20, ext_calb, ext_na = [], [], [], []
        for f in range(5):
            sf = splits[f]
            itr, iva, ite = np.where(sf == 0)[0], np.where(sf == 1)[0], np.where(sf == 3)[0]
            ss = SafeStandardizer().fit(xs_in[itr])
            st = SafeStandardizer().fit(xt_in[itr])
            xsn, xtn = ss.transform(xs_in), st.transform(xt_in)
            exsn, extn = ss.transform(xs_ex), st.transform(xt_ex)

            tcn, tst = train_causal_moderntcn(
                xsn[itr], y_life[itr], y_soh[itr], m_soh[itr], alive[itr],
                xsn[iva], y_life[iva], y_soh[iva], m_soh[iva], alive[iva], seed=42, epochs=75,
            )
            lgbm = LightGBMCheckpointForecaster(seed=42).fit(
                xtn[itr], y_life[itr], y_soh[itr], m_soh[itr], alive[itr],
                xtn[iva], y_life[iva], y_soh[iva], m_soh[iva], alive[iva],
            )
            ml_te = 0.65 * lgbm.predict(xtn[ite])[0] + 0.35 * predict_causal_moderntcn(tcn, tst, xsn[ite])[0]
            ml_ex = 0.65 * lgbm.predict(extn)[0] + 0.35 * predict_causal_moderntcn(tcn, tst, exsn)[0]
            al20 = alive[ite, 1] > 0.5
            cv_k20.append(float(np.mean(np.where(al20, np.abs(y_life[ite] - ml_te[:, 1]), 0.0))))
            ext_k20.append(float(np.mean(np.abs(ey_life - ml_ex[:, 1]))))
            ext_calb.append(float(np.mean(np.abs(ey_life[e_labs == "CALB"] - ml_ex[e_labs == "CALB", 1]))))
            ext_na.append(float(np.mean(np.abs(ey_life[e_labs == "NA-ion"] - ml_ex[e_labs == "NA-ion", 1]))))
            del tcn, lgbm
        res_out[tag] = {
            "cv_K20_logL_mae": round(float(np.mean(cv_k20)), 4),
            "ext_6lab_K20_logL_mae": round(float(np.mean(ext_k20)), 4),
            "ext_NAion_K20_logL_mae": round(float(np.mean(ext_na)), 4),
            "ext_CALB_K20_logL_mae": round(float(np.mean(ext_calb)), 4),
        }
    return res_out


def main() -> None:
    parser = argparse.ArgumentParser(description="Run frozen-budget and external evaluations.")
    parser.add_argument("--use-live-llm", action="store_true",
                        help="Use Qwen decisions produced by step3 instead of archived decisions.")
    args = parser.parse_args()
    s4 = json.loads((cfg.RESULTS_DIR / "stage4_full_results.json").read_text(encoding="utf-8"))
    qwen = ablation_inputs(cfg.WORKSPACE, s4 if args.use_live_llm else None)
    print("Qwen threshold source:", qwen["source"], flush=True)
    t_start = time.monotonic()
    d = dict(np.load(cfg.CACHE_DIR / "cache_009_activebatt.npz", allow_pickle=True))
    X_seq = d["int_X_seq"]
    X_tab = extract_causal_checkpoint_features(X_seq, d["int_cyc_valid"], d["int_m_t_seq"], cfg.CHECKPOINTS)
    y_life = d["int_y_life"]
    eol = d["int_eol_cycle"]
    y_soh = d["int_y_soh_fut"]
    m_soh = d["int_m_soh_fut"]
    alive = d["int_alive_mask"]
    labs = d["int_lab"]
    groups = d["int_group"]
    cyc_dur = d["int_cyc_dur_hr"]

    ext_X_seq = d["ext_X_seq"]
    ext_X_tab = extract_causal_checkpoint_features(ext_X_seq, d["ext_cyc_valid"], d["ext_m_t_seq"], cfg.CHECKPOINTS)
    ext_y_life = d["ext_y_life"]
    ext_eol = d["ext_eol_cycle"]
    ext_y_soh = d["ext_y_soh_fut"]
    ext_m_soh = d["ext_m_soh_fut"]
    ext_alive = d["ext_alive_mask"]
    ext_labs = d["ext_lab"]
    ext_dur = d["ext_cyc_dur_hr"]

    # Also build pre-fix CALB (8 0C cells masked) for exact sensitivity comparison!
    ext_mt_zero0 = d["ext_m_t_seq"].copy()
    ext_seq_zero0 = ext_X_seq.copy()
    calb_0_mask = np.array([str(c).startswith("CALB_0_") for c in d["ext_cell_id"]])
    ext_mt_zero0[calb_0_mask] = 0
    ext_seq_zero0[calb_0_mask, :, 14] = 0.0
    ext_tab_zero0 = extract_causal_checkpoint_features(ext_seq_zero0, d["ext_cyc_valid"], ext_mt_zero0, cfg.CHECKPOINTS)

    # Save/resume raw Dual-Engine predictions per unit in lightweight npz cache
    cache_units_dir = cfg.RESULTS_DIR / "rev_dual_units"
    cache_units_dir.mkdir(parents=True, exist_ok=True)

    regimes = [
        ("cv_7lab", False, d["int_splits_cv"], True),
        ("group_5lab", True, d["int_splits_group"], False),
    ]

    # Containers for aggregated analysis
    final_out: Dict[str, object] = {
        "qwen_provenance": qwen,
        "hardware": {
            "cpu": platform.processor(),
            "cpu_cores": os.cpu_count(),
            "ram_gb": round(psutil.virtual_memory().total / 1e9, 1),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "torch_version": torch.__version__,
            "lightgbm_version": lgb.__version__,
            "numpy_version": np.__version__,
        }
    }

    latency_report = None
    xai_25_global = []
    xai_25_within = []
    xai_25_seq = []

    feat_groups_tab = {
        "capacity_fade_slope": list(range(0, 17)),
        "rebound_and_noise": list(range(17, 21)),
        "ce_and_crate": list(range(21, 27)),
        "affine_voltage_shape": list(range(27, 44)),
        "temp_mask_and_progress": list(range(44, 51)),
    }
    feat_groups_seq = {
        "capacity_dynamics_seq": [0, 1, 2, 3],
        "ce_and_crate_seq": [4, 13],
        "affine_voltage_seq": [5, 6, 7, 8, 9, 10, 11, 12],
        "temp_masked_seq": [14],
    }

    for rname, use_grp, splits_arr, run_ext_xai in regimes:
        print(f"\n================ {rname} (25 units) ================", flush=True)
        unit_recs = []

        for f in range(5):
            sf = splits_arr[f]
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

            e_seq_n = std_seq.transform(ext_X_seq) if run_ext_xai else None
            e_tab_n = std_tab.transform(ext_X_tab) if run_ext_xai else None
            e_seq_z0 = std_seq.transform(ext_seq_zero0) if run_ext_xai else None
            e_tab_z0 = std_tab.transform(ext_tab_zero0) if run_ext_xai else None

            for s in cfg.SEEDS:
                ukey = f"{rname}_f{f}_s{s}"
                upath = cache_units_dir / f"{ukey}.npz"
                need_models = (not upath.is_file()) or run_ext_xai

                if upath.is_file() and not run_ext_xai:
                    u = dict(np.load(upath, allow_pickle=True))
                    l_sd, s_sd = float(u["l_sd"]), float(u["s_sd"])
                    ml_lgb_oof, ms_lgb_oof = u["ml_lgb_oof"], u["ms_lgb_oof"]
                    ml_tcn_oof, ms_tcn_oof = u["ml_tcn_oof"], u["ms_tcn_oof"]
                    ml_lgb_ca, ms_lgb_ca = u["ml_lgb_ca"], u["ms_lgb_ca"]
                    ml_tcn_ca, ms_tcn_ca = u["ml_tcn_ca"], u["ms_tcn_ca"]
                    ml_lgb_te, ms_lgb_te = u["ml_lgb_te"], u["ms_lgb_te"]
                    ml_tcn_te, ms_tcn_te = u["ml_tcn_te"], u["ms_tcn_te"]
                    sl_ens_oof, ss_ens_oof = u["sl_ens_oof"], u["ss_ens_oof"]
                    sl_ens_ca, ss_ens_ca = u["sl_ens_ca"], u["ss_ens_ca"]
                    sl_ens_te, ss_ens_te = u["sl_ens_te"], u["ss_ens_te"]
                    tcn, lgbm, sc_ens = None, None, None
                else:
                    tu = time.monotonic()
                    GUARD.check(ukey)
                    oof = dual_engine_oof(
                        idx_dev, X_seq_n, X_tab_n, y_life, y_soh, m_soh, alive, labs, groups,
                        use_group=use_grp, seed=s, epochs_oof=60,
                    )
                    ml_lgb_oof, ms_lgb_oof = oof["ml_lgb"], oof["ms_lgb"]
                    ml_tcn_oof, ms_tcn_oof = oof["ml_tcn"], oof["ms_tcn"]

                    tcn, tcn_st = train_causal_moderntcn(
                        X_seq_n[idx_tr], y_life[idx_tr], y_soh[idx_tr], m_soh[idx_tr], alive[idx_tr],
                        X_seq_n[idx_va], y_life[idx_va], y_soh[idx_va], m_soh[idx_va], alive[idx_va],
                        seed=s, epochs=75,
                    )
                    l_sd, s_sd = tcn_st["l_sd"], tcn_st["s_sd"]
                    ml_tcn_ca, ms_tcn_ca, _ = predict_causal_moderntcn(tcn, tcn_st, X_seq_n[idx_ca])
                    ml_tcn_te, ms_tcn_te, _ = predict_causal_moderntcn(tcn, tcn_st, X_seq_n[idx_te])

                    lgbm = LightGBMCheckpointForecaster(seed=s).fit(
                        X_tab_n[idx_tr], y_life[idx_tr], y_soh[idx_tr], m_soh[idx_tr], alive[idx_tr],
                        X_tab_n[idx_va], y_life[idx_va], y_soh[idx_va], m_soh[idx_va], alive[idx_va],
                    )
                    ml_lgb_ca, ms_lgb_ca = lgbm.predict(X_tab_n[idx_ca])
                    ml_lgb_te, ms_lgb_te = lgbm.predict(X_tab_n[idx_te])

                    ml_ens_oof = 0.65 * ml_lgb_oof + 0.35 * ml_tcn_oof
                    ms_ens_oof = 0.35 * ms_lgb_oof + 0.65 * ms_tcn_oof
                    dis_oof = np.abs(ml_tcn_oof - ml_lgb_oof)
                    dis_ca = np.abs(ml_tcn_ca - ml_lgb_ca)
                    dis_te = np.abs(ml_tcn_te - ml_lgb_te)

                    sf_oof = np.concatenate([X_tab_n[idx_dev], (dis_oof / max(l_sd, 1e-4))[..., None]], axis=-1)
                    sf_ca = np.concatenate([X_tab_n[idx_ca], (dis_ca / max(l_sd, 1e-4))[..., None]], axis=-1)
                    sf_te = np.concatenate([X_tab_n[idx_te], (dis_te / max(l_sd, 1e-4))[..., None]], axis=-1)
                    sc_ens = fit_detached_neural_scale(
                        sf_oof, y_life[idx_dev, None] - ml_ens_oof, y_soh[idx_dev] - ms_ens_oof,
                        m_soh[idx_dev], alive[idx_dev], l_sd, s_sd, seed=s + 23,
                    )
                    sl_ens_oof, ss_ens_oof = predict_detached_scale(sc_ens, sf_oof, l_sd, s_sd)
                    sl_ens_ca, ss_ens_ca = predict_detached_scale(sc_ens, sf_ca, l_sd, s_sd)
                    sl_ens_te, ss_ens_te = predict_detached_scale(sc_ens, sf_te, l_sd, s_sd)

                    save_d = dict(
                        l_sd=np.array(l_sd), s_sd=np.array(s_sd),
                        ml_lgb_oof=ml_lgb_oof, ms_lgb_oof=ms_lgb_oof, ml_tcn_oof=ml_tcn_oof, ms_tcn_oof=ms_tcn_oof,
                        ml_lgb_ca=ml_lgb_ca, ms_lgb_ca=ms_lgb_ca, ml_tcn_ca=ml_tcn_ca, ms_tcn_ca=ms_tcn_ca,
                        ml_lgb_te=ml_lgb_te, ms_lgb_te=ms_lgb_te, ml_tcn_te=ml_tcn_te, ms_tcn_te=ms_tcn_te,
                        sl_ens_oof=sl_ens_oof, ss_ens_oof=ss_ens_oof,
                        sl_ens_ca=sl_ens_ca, ss_ens_ca=ss_ens_ca, sl_ens_te=sl_ens_te, ss_ens_te=ss_ens_te,
                    )
                    if run_ext_xai:
                        ml_t_e, ms_t_e, _ = predict_causal_moderntcn(tcn, tcn_st, e_seq_n)
                        ml_l_e, ms_l_e = lgbm.predict(e_tab_n)
                        ml_e = 0.65 * ml_l_e + 0.35 * ml_t_e
                        ms_e = 0.35 * ms_l_e + 0.65 * ms_t_e
                        dis_e = np.abs(ml_t_e - ml_l_e)
                        sf_e = np.concatenate([e_tab_n, (dis_e / max(l_sd, 1e-4))[..., None]], axis=-1)
                        sl_e, ss_e = predict_detached_scale(sc_ens, sf_e, l_sd, s_sd)

                        # Sensitivity check: pre-fix CALB with 0C zeroed
                        ml_t_z0, ms_t_z0, _ = predict_causal_moderntcn(tcn, tcn_st, e_seq_z0)
                        ml_l_z0, ms_l_z0 = lgbm.predict(e_tab_z0)
                        ml_ez0 = 0.65 * ml_l_z0 + 0.35 * ml_t_z0
                        save_d.update(ml_e=ml_e, ms_e=ms_e, sl_e=sl_e, ss_e=ss_e, dis_e=dis_e, ml_ez0=ml_ez0)
                    np.savez_compressed(upath, **save_d)
                    print(f"  trained {ukey} in {time.monotonic()-tu:.1f}s", flush=True)

                # Dual-Engine combinations
                ml_ens_oof = 0.65 * ml_lgb_oof + 0.35 * ml_tcn_oof
                ms_ens_oof = 0.35 * ms_lgb_oof + 0.65 * ms_tcn_oof
                ml_ens_ca = 0.65 * ml_lgb_ca + 0.35 * ml_tcn_ca
                ms_ens_ca = 0.35 * ms_lgb_ca + 0.65 * ms_tcn_ca
                ml_ens_te = 0.65 * ml_lgb_te + 0.35 * ml_tcn_te
                ms_ens_te = 0.35 * ms_lgb_te + 0.65 * ms_tcn_te
                dis_oof = np.abs(ml_tcn_oof - ml_lgb_oof)
                dis_ca = np.abs(ml_tcn_ca - ml_lgb_ca)
                dis_te = np.abs(ml_tcn_te - ml_lgb_te)

                # Agent state matrices
                st_dev = build_agent_state_matrix(X_tab_n[idx_dev], ml_ens_oof, sl_ens_oof, ms_ens_oof, ss_ens_oof, l_sd, s_sd, fp_mu, fp_sd, epistemic_disagree=dis_oof)
                st_ca = build_agent_state_matrix(X_tab_n[idx_ca], ml_ens_ca, sl_ens_ca, ms_ens_ca, ss_ens_ca, l_sd, s_sd, fp_mu, fp_sd, epistemic_disagree=dis_ca)
                st_te = build_agent_state_matrix(X_tab_n[idx_te], ml_ens_te, sl_ens_te, ms_ens_te, ss_ens_te, l_sd, s_sd, fp_mu, fp_sd, epistemic_disagree=dis_te)

                # Calibrators on independent cal_cp
                fp_ca = X_tab_n[idx_ca][:, 0, :][:, [5, 8, 18, 20, 27, 39]]
                cp_any = AnytimeValidSeqCP(alpha=0.10).fit(
                    y_life[idx_ca], ml_ens_ca, sl_ens_ca, y_soh[idx_ca], ms_ens_ca, ss_ens_ca,
                    m_soh[idx_ca], alive[idx_ca], labs=labs[idx_ca], fingerprints=fp_ca,
                )
                cp_mar_j = MarginalSplitCP(alpha=0.10).fit(y_life[idx_ca], ml_ens_ca, sl_ens_ca, y_soh[idx_ca], ms_ens_ca, ss_ens_ca, m_soh[idx_ca], alive[idx_ca])
                cp_mar_l = MarginalSplitCP(alpha=0.10).fit(y_life[idx_ca], ml_ens_ca, sl_ens_ca, y_soh[idx_ca], ms_ens_ca, ss_ens_ca, np.zeros_like(m_soh[idx_ca]), alive[idx_ca])
                cp_bon_j = BonferroniSeqCP(alpha=0.10).fit(y_life[idx_ca], ml_ens_ca, sl_ens_ca, y_soh[idx_ca], ms_ens_ca, ss_ens_ca, m_soh[idx_ca], alive[idx_ca])
                cp_bon_l = BonferroniSeqCP(alpha=0.10).fit(y_life[idx_ca], ml_ens_ca, sl_ens_ca, y_soh[idx_ca], ms_ens_ca, ss_ens_ca, np.zeros_like(m_soh[idx_ca]), alive[idx_ca])

                # Helper for full 5-calibrator evaluation of any frozen stopping decision (X04 + X05!)
                def eval_all_calibrators(si_te, sc_te, ne_te, si_ca, ne_ca):
                    n_t = len(idx_te)
                    qj_pol, ql_pol = policy_specific_stopped_cp(
                        y_life[idx_ca], ml_ens_ca, sl_ens_ca, y_soh[idx_ca], ms_ens_ca, ss_ens_ca,
                        m_soh[idx_ca], alive[idx_ca], si_ca, ne_ca, alpha=0.10,
                    )
                    q_mon_j = np.array([cp_any.threshold_for_lab(str(lv), True) for lv in labs[idx_te]])
                    q_mon_l = np.array([cp_any.threshold_for_lab_life(str(lv), True) for lv in labs[idx_te]])
                    return {
                        "marginal_cp": eval_detailed(y_life[idx_te], eol[idx_te], y_soh[idx_te], m_soh[idx_te], labs[idx_te], cyc_dur[idx_te], ml_ens_te, sl_ens_te, ms_ens_te, ss_ens_te, si_te, sc_te, ne_te, cp_mar_j.q_by_cp_[si_te], cp_mar_l.q_by_cp_[si_te]),
                        "policy_specific_cp": eval_detailed(y_life[idx_te], eol[idx_te], y_soh[idx_te], m_soh[idx_te], labs[idx_te], cyc_dur[idx_te], ml_ens_te, sl_ens_te, ms_ens_te, ss_ens_te, si_te, sc_te, ne_te, np.full(n_t, qj_pol), np.full(n_t, ql_pol)),
                        "anytime_valid_cp": eval_detailed(y_life[idx_te], eol[idx_te], y_soh[idx_te], m_soh[idx_te], labs[idx_te], cyc_dur[idx_te], ml_ens_te, sl_ens_te, ms_ens_te, ss_ens_te, si_te, sc_te, ne_te, np.full(n_t, cp_any.q_global_), np.full(n_t, cp_any.q_life_)),
                        "mondrian_anytime": eval_detailed(y_life[idx_te], eol[idx_te], y_soh[idx_te], m_soh[idx_te], labs[idx_te], cyc_dur[idx_te], ml_ens_te, sl_ens_te, ms_ens_te, ss_ens_te, si_te, sc_te, ne_te, q_mon_j, q_mon_l),
                        "bonferroni_8cp": eval_detailed(y_life[idx_te], eol[idx_te], y_soh[idx_te], m_soh[idx_te], labs[idx_te], cyc_dur[idx_te], ml_ens_te, sl_ens_te, ms_ens_te, ss_ens_te, si_te, sc_te, ne_te, cp_bon_j.q_by_cp_[si_te], cp_bon_l.q_by_cp_[si_te]),
                    }

                # 1. X03 + X04 + X05: Frozen dev-selected FittedQ (<=20c & <=30c)
                lam20, pol_fq20, dev_cyc_fq20 = select_frozen_dev_fittedq(
                    st_dev, y_life[idx_dev], eol[idx_dev], ml_ens_oof, sl_ens_oof, y_soh[idx_dev], ms_ens_oof, ss_ens_oof, m_soh[idx_dev], alive[idx_dev], l_sd, s_sd, 20.0
                )
                si_fq20_te, sc_fq20_te, ne_fq20_te, _ = pol_fq20.decide(st_te, alive[idx_te], eol[idx_te])
                si_fq20_ca, _, ne_fq20_ca, _ = pol_fq20.decide(st_ca, alive[idx_ca], eol[idx_ca])
                fq20_cals = eval_all_calibrators(si_fq20_te, sc_fq20_te, ne_fq20_te, si_fq20_ca, ne_fq20_ca)

                lam30, pol_fq30, dev_cyc_fq30 = select_frozen_dev_fittedq(
                    st_dev, y_life[idx_dev], eol[idx_dev], ml_ens_oof, sl_ens_oof, y_soh[idx_dev], ms_ens_oof, ss_ens_oof, m_soh[idx_dev], alive[idx_dev], l_sd, s_sd, 30.0
                )
                si_fq30_te, sc_fq30_te, ne_fq30_te, _ = pol_fq30.decide(st_te, alive[idx_te], eol[idx_te])
                si_fq30_ca, _, ne_fq30_ca, _ = pol_fq30.decide(st_ca, alive[idx_ca], eol[idx_ca])
                fq30_cals = eval_all_calibrators(si_fq30_te, sc_fq30_te, ne_fq30_te, si_fq30_ca, ne_fq30_ca)

                # Also frozen dev-selected SimplexVoI (<=20c)
                voi_ens = SimplexVoIStopPolicy().fit(st_dev, y_life[idx_dev], eol[idx_dev], ml_ens_oof, alive[idx_dev], seed=s)
                thr20, dev_cyc_sv20 = select_frozen_dev_simplex(voi_ens, st_dev, alive[idx_dev], eol[idx_dev], 20.0)
                si_sv20_te, sc_sv20_te, ne_sv20_te = voi_ens.decide_at_threshold(st_te, thr20, alive[idx_te], eol[idx_te])
                si_sv20_ca, _, ne_sv20_ca = voi_ens.decide_at_threshold(st_ca, thr20, alive[idx_ca], eol[idx_ca])
                sv20_cals = eval_all_calibrators(si_sv20_te, sc_sv20_te, ne_sv20_te, si_sv20_ca, ne_sv20_ca)

                # 2. X05 (M27): Fixed-K=20 & K=30 under BOTH Dedicated Single-Checkpoint CP AND Shared Anytime-Valid CP!
                fixed_k_eval = {}
                for k_cp in (10, 20, 30, 40, 50, 60, 80, 100):
                    ci = cfg.CHECKPOINTS.index(k_cp)
                    ne_fk = alive[idx_te, ci] == 0
                    si_fk = np.full(len(idx_te), ci, dtype=np.int32)
                    sc_fk = np.where(ne_fk, eol[idx_te], k_cp).astype(np.int32)
                    fixed_k_eval[f"K{k_cp}_dedicated_cp"] = eval_detailed(
                        y_life[idx_te], eol[idx_te], y_soh[idx_te], m_soh[idx_te], labs[idx_te], cyc_dur[idx_te],
                        ml_ens_te, sl_ens_te, ms_ens_te, ss_ens_te, si_fk, sc_fk, ne_fk,
                        np.full(len(idx_te), cp_mar_j.q_by_cp_[ci]), np.full(len(idx_te), cp_mar_l.q_by_cp_[ci]),
                    )
                    fixed_k_eval[f"K{k_cp}_shared_anytime_cp"] = eval_detailed(
                        y_life[idx_te], eol[idx_te], y_soh[idx_te], m_soh[idx_te], labs[idx_te], cyc_dur[idx_te],
                        ml_ens_te, sl_ens_te, ms_ens_te, ss_ens_te, si_fk, sc_fk, ne_fk,
                        np.full(len(idx_te), cp_any.q_global_), np.full(len(idx_te), cp_any.q_life_),
                    )

                # 3. X06: Common-observable-subset SOH comparison (FittedQ frozen <=20c vs Fixed-K=20 on identical cells & common cp!)
                rows_te = np.arange(len(idx_te))
                soh_ok_fq = (~ne_fq20_te) & (m_soh[idx_te, si_fq20_te] > 0.5)
                soh_ok_k20 = (alive[idx_te, 1] > 0.5) & (m_soh[idx_te, 1] > 0.5)
                soh_common = soh_ok_fq & soh_ok_k20
                common_soh = {
                    "n_common_cells": int(soh_common.sum()),
                    "fq20_soh_mae_on_common": round(float(np.mean(np.abs(y_soh[idx_te][rows_te[soh_common], si_fq20_te[soh_common]] - ms_ens_te[rows_te[soh_common], si_fq20_te[soh_common]]))), 4),
                    "fixedK20_soh_mae_on_common": round(float(np.mean(np.abs(y_soh[idx_te][soh_common, 1] - ms_ens_te[soh_common, 1]))), 4),
                    "fixedK10_soh_mae_all": round(float(np.mean(np.abs(y_soh[idx_te][(alive[idx_te, 0] > 0.5) & (m_soh[idx_te, 0] > 0.5), 0] - ms_ens_te[(alive[idx_te, 0] > 0.5) & (m_soh[idx_te, 0] > 0.5), 0]))), 4),
                }

                # 4. X09: FittedQ State Ablations (-dw, -dOOD, -both) & Matched-Distribution Random Stopping!
                ablation_specs = {
                    "full_7d": [0, 1, 2, 3, 4, 5, 6],
                    "no_dw_6d": [0, 1, 2, 3, 5, 6],
                    "no_ood_6d": [0, 1, 2, 3, 4, 5],
                    "no_dw_no_ood_5d": [0, 1, 2, 3, 5],
                }
                state_abls = {}
                for aname, cols in ablation_specs.items():
                    # Compute nAUC[10,60] over 9-lambda sweep + frozen <=20c
                    pts_a = []
                    for lam_a in FQ_LAMBDAS_9:
                        pa = FittedQStopPolicy(lambda_cost=lam_a, ridge_alpha=40.0, enable_escalate=False).fit(
                            st_dev[:, :, cols], y_life[idx_dev], eol[idx_dev], ml_ens_oof, sl_ens_oof, y_soh[idx_dev], ms_ens_oof, ss_ens_oof, m_soh[idx_dev], alive[idx_dev], l_sd, s_sd,
                        )
                        sia, sca, nea, _ = pa.decide(st_te[:, :, cols], alive[idx_te], eol[idx_te])
                        err_a = np.where(nea, 0.0, np.abs(y_life[idx_te] - ml_ens_te[rows_te, sia]))
                        pts_a.append((float(np.mean(sca)), float(np.mean(err_a))))
                    auc_a = pareto_auc_cost_mae(pts_a, 10.0, 60.0)
                    _, pa20, _ = select_frozen_dev_fittedq(
                        st_dev, y_life[idx_dev], eol[idx_dev], ml_ens_oof, sl_ens_oof, y_soh[idx_dev], ms_ens_oof, ss_ens_oof, m_soh[idx_dev], alive[idx_dev], l_sd, s_sd, 20.0, keep_cols=cols
                    )
                    sia20, sca20, nea20, _ = pa20.decide(st_te[:, :, cols], alive[idx_te], eol[idx_te])
                    err_a20 = np.where(nea20, 0.0, np.abs(y_life[idx_te] - ml_ens_te[rows_te, sia20]))
                    state_abls[aname] = {
                        "nAUC_10_60": round(auc_a, 5),
                        "frozen20_cycles": round(float(np.mean(sca20)), 3),
                        "frozen20_mae": round(float(np.mean(err_a20)), 5),
                    }

                # Matched-Distribution Random Stopping (same empirical stopping distribution as FittedQ frozen <=20c!)
                _, sc_dev_fq20, _, _ = pol_fq20.decide(st_dev, alive[idx_dev], eol[idx_dev])
                # Empirical checkpoint index distribution on dev
                si_dev_fq20, _, _, _ = pol_fq20.decide(st_dev, alive[idx_dev], eol[idx_dev])
                probs_cp = np.bincount(si_dev_fq20, minlength=len(cfg.CHECKPOINTS)).astype(np.float64)
                probs_cp = probs_cp / max(probs_cp.sum(), 1.0)
                rng_rand = np.random.default_rng(s + 1000 * f + 77)
                rand_cycs, rand_maes = [], []
                rand_err_accum = np.zeros(len(idx_te), dtype=np.float64)
                for _ in range(25):
                    drawn_idx = rng_rand.choice(len(cfg.CHECKPOINTS), size=len(idx_te), p=probs_cp)
                    # Respect natural EOL truncation symmetrically
                    ne_r = alive[idx_te, drawn_idx] == 0
                    sc_r = np.where(ne_r, eol[idx_te], np.array(cfg.CHECKPOINTS)[drawn_idx])
                    er_r = np.where(ne_r, 0.0, np.abs(y_life[idx_te] - ml_ens_te[rows_te, drawn_idx]))
                    rand_cycs.append(float(np.mean(sc_r)))
                    rand_maes.append(float(np.mean(er_r)))
                    rand_err_accum += er_r / 25.0
                state_abls["matched_dist_random_stop"] = {
                    "frozen20_cycles": round(float(np.mean(rand_cycs)), 3),
                    "frozen20_mae": round(float(np.mean(rand_maes)), 5),
                    "err_logl_vec": rand_err_accum,
                }

                # Fusion weight sensitivity on Fixed-K=20 and Fixed nAUC[10,60]
                fusion_sens = {}
                for fname, wl in (("lgb_only_100_0", 1.0), ("balanced_50_50", 0.50), ("dual_65_35", 0.65), ("tcn_only_0_100", 0.0)):
                    ml_f = wl * ml_lgb_te + (1.0 - wl) * ml_tcn_te
                    ms_f = (1.0 - wl) * ms_lgb_te + wl * ms_tcn_te
                    pts_f = []
                    for ci_f, cp_f in enumerate(cfg.CHECKPOINTS):
                        ne_f = alive[idx_te, ci_f] == 0
                        sc_f = np.where(ne_f, eol[idx_te], cp_f)
                        er_f = np.where(ne_f, 0.0, np.abs(y_life[idx_te] - ml_f[:, ci_f]))
                        pts_f.append((float(np.mean(sc_f)), float(np.mean(er_f))))
                    al20 = alive[idx_te, 1] > 0.5
                    soh20 = al20 & (m_soh[idx_te, 1] > 0.5)
                    fusion_sens[fname] = {
                        "nAUC_10_60": round(pareto_auc_cost_mae(pts_f, 10.0, 60.0), 5),
                        "K20_logL_mae": round(float(np.mean(np.where(al20, np.abs(y_life[idx_te] - ml_f[:, 1]), 0.0))), 5),
                        "K20_soh_mae": round(float(np.mean(np.abs(y_soh[idx_te][soh20, 1] - ms_f[soh20, 1]))), 4),
                    }

                # 5. X04 + X07 + X12: External 6-Lab Zero-Contact (CV regime!)
                ext_unit = None
                if run_ext_xai:
                    u_ext = dict(np.load(upath, allow_pickle=True))
                    ml_e, ms_e, sl_e, ss_e, dis_e = u_ext["ml_e"], u_ext["ms_e"], u_ext["sl_e"], u_ext["ss_e"], u_ext["dis_e"]
                    ml_ez0 = u_ext["ml_ez0"]
                    st_e = build_agent_state_matrix(e_tab_n, ml_e, sl_e, ms_e, ss_e, l_sd, s_sd, fp_mu, fp_sd, epistemic_disagree=dis_e)
                    fp_e = e_tab_n[:, 0, :][:, [5, 8, 18, 20, 27, 39]]
                    wcp_det = wcp_detailed_thresholds(cp_any, fp_e, bandwidth=2.5, n_eff_min=9.0)
                    acc_mask_wcp = ~wcp_det["abstained"]

                    # (a) FittedQ frozen <=20c on 6 external labs!
                    si_efq20, sc_efq20, ne_efq20, _ = pol_fq20.decide(st_e, ext_alive, ext_eol)
                    qj_pol_e, ql_pol_e = policy_specific_stopped_cp(
                        y_life[idx_ca], ml_ens_ca, sl_ens_ca, y_soh[idx_ca], ms_ens_ca, ss_ens_ca,
                        m_soh[idx_ca], alive[idx_ca], si_fq20_ca, ne_fq20_ca, alpha=0.10,
                    )
                    ext_fq20_global = eval_detailed(
                        ext_y_life, ext_eol, ext_y_soh, ext_m_soh, ext_labs, ext_dur,
                        ml_e, sl_e, ms_e, ss_e, si_efq20, sc_efq20, ne_efq20,
                        np.full(len(fp_e), cp_any.q_global_), np.full(len(fp_e), cp_any.q_life_),
                        common_accepted_mask=acc_mask_wcp,
                    )
                    ext_fq20_wcp = eval_detailed(
                        ext_y_life, ext_eol, ext_y_soh, ext_m_soh, ext_labs, ext_dur,
                        ml_e, sl_e, ms_e, ss_e, si_efq20, sc_efq20, ne_efq20,
                        wcp_det["q_joint"], wcp_det["q_life"],
                        common_accepted_mask=acc_mask_wcp,
                    )
                    ext_fq20_polcp = eval_detailed(
                        ext_y_life, ext_eol, ext_y_soh, ext_m_soh, ext_labs, ext_dur,
                        ml_e, sl_e, ms_e, ss_e, si_efq20, sc_efq20, ne_efq20,
                        np.full(len(fp_e), qj_pol_e), np.full(len(fp_e), ql_pol_e),
                        common_accepted_mask=acc_mask_wcp,
                    )

                    # Full FittedQ 9-lambda external sweep
                    ext_fq_sweep = {}
                    for lam_e in FQ_LAMBDAS_9:
                        pf_e = FittedQStopPolicy(lambda_cost=lam_e, ridge_alpha=40.0, enable_escalate=False).fit(
                            st_dev, y_life[idx_dev], eol[idx_dev], ml_ens_oof, sl_ens_oof, y_soh[idx_dev], ms_ens_oof, ss_ens_oof, m_soh[idx_dev], alive[idx_dev], l_sd, s_sd,
                        )
                        si_es, sc_es, ne_es, _ = pf_e.decide(st_e, ext_alive, ext_eol)
                        ext_fq_sweep[str(lam_e)] = eval_detailed(
                            ext_y_life, ext_eol, ext_y_soh, ext_m_soh, ext_labs, ext_dur,
                            ml_e, sl_e, ms_e, ss_e, si_es, sc_es, ne_es, wcp_det["q_joint"], wcp_det["q_life"],
                        )

                    # (b) SimplexVoI external (thr=0.38, thr=0.90, AND LLM snapped thresholds per lab — X12!)
                    si_esv38, sc_esv38, ne_esv38 = voi_ens.decide_at_threshold(st_e, 0.38, ext_alive, ext_eol)
                    si_esv90, sc_esv90, ne_esv90 = voi_ens.decide_at_threshold(st_e, 0.90, ext_alive, ext_eol)
                    si_esv20, sc_esv20, ne_esv20 = voi_ens.decide_at_threshold(st_e, thr20, ext_alive, ext_eol)

                    # LLM per-lab snapped thresholds evaluated directly on cell level!
                    si_llm = np.zeros(len(ext_y_life), dtype=np.int32)
                    sc_llm = np.zeros(len(ext_y_life), dtype=np.int32)
                    ne_llm = np.zeros(len(ext_y_life), dtype=bool)
                    for lv, l_thr in qwen["thresholds"].items():
                        lm = ext_labs == lv
                        si_l, sc_l, ne_l = voi_ens.decide_at_threshold(st_e[lm], l_thr, ext_alive[lm], ext_eol[lm])
                        si_llm[lm], sc_llm[lm], ne_llm[lm] = si_l, sc_l, ne_l

                    # Uniform cycle-matched (~0.32..0.38 interpolation for cell-level paired diff)
                    si_esv32, sc_esv32, ne_esv32 = voi_ens.decide_at_threshold(st_e, 0.32, ext_alive, ext_eol)

                    ext_sv38_global = eval_detailed(ext_y_life, ext_eol, ext_y_soh, ext_m_soh, ext_labs, ext_dur, ml_e, sl_e, ms_e, ss_e, si_esv38, sc_esv38, ne_esv38, np.full(len(fp_e), cp_any.q_global_), np.full(len(fp_e), cp_any.q_life_), common_accepted_mask=acc_mask_wcp)
                    ext_sv38_wcp = eval_detailed(ext_y_life, ext_eol, ext_y_soh, ext_m_soh, ext_labs, ext_dur, ml_e, sl_e, ms_e, ss_e, si_esv38, sc_esv38, ne_esv38, wcp_det["q_joint"], wcp_det["q_life"], common_accepted_mask=acc_mask_wcp)
                    ext_sv90_wcp = eval_detailed(ext_y_life, ext_eol, ext_y_soh, ext_m_soh, ext_labs, ext_dur, ml_e, sl_e, ms_e, ss_e, si_esv90, sc_esv90, ne_esv90, wcp_det["q_joint"], wcp_det["q_life"], common_accepted_mask=acc_mask_wcp)
                    ext_sv20_wcp = eval_detailed(ext_y_life, ext_eol, ext_y_soh, ext_m_soh, ext_labs, ext_dur, ml_e, sl_e, ms_e, ss_e, si_esv20, sc_esv20, ne_esv20, wcp_det["q_joint"], wcp_det["q_life"], common_accepted_mask=acc_mask_wcp)
                    ext_llm_wcp = eval_detailed(ext_y_life, ext_eol, ext_y_soh, ext_m_soh, ext_labs, ext_dur, ml_e, sl_e, ms_e, ss_e, si_llm, sc_llm, ne_llm, wcp_det["q_joint"], wcp_det["q_life"], common_accepted_mask=acc_mask_wcp)
                    ext_sv32_wcp = eval_detailed(ext_y_life, ext_eol, ext_y_soh, ext_m_soh, ext_labs, ext_dur, ml_e, sl_e, ms_e, ss_e, si_esv32, sc_esv32, ne_esv32, wcp_det["q_joint"], wcp_det["q_life"], common_accepted_mask=acc_mask_wcp)

                    # CALB 0C restoration sensitivity (K=20 MAE on CALB)
                    cm = ext_labs == "CALB"
                    calb_sens = {
                        "calb_restored_0C_K20_mae": round(float(np.mean(np.abs(ext_y_life[cm] - ml_e[cm, 1]))), 4),
                        "calb_zeroed_0C_K20_mae": round(float(np.mean(np.abs(ext_y_life[cm] - ml_ez0[cm, 1]))), 4),
                    }

                    ext_unit = {
                        "wcp_abstention_decomp": {
                            "mass_fail_pct": round(float(np.mean(wcp_det["mass_fail"])) * 100.0, 2),
                            "ess_only_fail_pct": round(float(np.mean(wcp_det["ess_only_fail"])) * 100.0, 2),
                            "total_abstained_pct": round(float(np.mean(wcp_det["abstained"])) * 100.0, 2),
                            "per_lab_abstained_pct": {
                                str(lv): round(float(np.mean(wcp_det["abstained"][ext_labs == lv])) * 100.0, 2)
                                for lv in cfg.EXTERNAL_LABS
                            },
                            "per_lab_mass_fail_pct": {
                                str(lv): round(float(np.mean(wcp_det["mass_fail"][ext_labs == lv])) * 100.0, 2)
                                for lv in cfg.EXTERNAL_LABS
                            },
                            "per_lab_ess_only_fail_pct": {
                                str(lv): round(float(np.mean(wcp_det["ess_only_fail"][ext_labs == lv])) * 100.0, 2)
                                for lv in cfg.EXTERNAL_LABS
                            },
                        },
                        "fq20_global_cp": ext_fq20_global,
                        "fq20_wcp": ext_fq20_wcp,
                        "fq20_policy_cp": ext_fq20_polcp,
                        "fq_sweep_wcp": ext_fq_sweep,
                        "sv20_wcp": ext_sv20_wcp,
                        "sv38_global_cp": ext_sv38_global,
                        "sv38_wcp": ext_sv38_wcp,
                        "sv90_wcp": ext_sv90_wcp,
                        "sv32_wcp": ext_sv32_wcp,
                        "llm_wcp": ext_llm_wcp,
                        "calb_0c_sensitivity": calb_sens,
                    }

                # 6. X11: Multi-fold x multi-seed XAI (25 CV units!) on FittedQ (frozen <=20c):
                #    Global tabular permutation + Within-dataset conditional permutation + Sequence-branch permutation!
                if run_ext_xai and tcn is not None and lgbm is not None and sc_ens is not None:
                    base_fq_mae = fq20_cals["anytime_valid_cp"]["logL_mae"]
                    rng_x = np.random.default_rng(2026 + 100 * f + s)
                    g_glob, g_cond, g_seq = {}, {}, {}

                    for gname, cols in feat_groups_tab.items():
                        d_g, d_c = [], []
                        for _ in range(3):
                            # Global permutation
                            xt_p = X_tab_n[idx_te].copy()
                            xt_p[:, :, cols] = xt_p[rng_x.permutation(len(idx_te))][:, :, cols]
                            ml_lp, ms_lp = lgbm.predict(xt_p)
                            ml_ep = 0.65 * ml_lp + 0.35 * ml_tcn_te
                            ms_ep = 0.35 * ms_lp + 0.65 * ms_tcn_te
                            disp = np.abs(ml_tcn_te - ml_lp)
                            sl_ep, ss_ep = predict_detached_scale(sc_ens, np.concatenate([xt_p, (disp / max(l_sd, 1e-4))[..., None]], axis=-1), l_sd, s_sd)
                            st_p = build_agent_state_matrix(xt_p, ml_ep, sl_ep, ms_ep, ss_ep, l_sd, s_sd, fp_mu, fp_sd, epistemic_disagree=disp)
                            sip, _, nep, _ = pol_fq20.decide(st_p, alive[idx_te], eol[idx_te])
                            d_g.append(float(np.mean(np.where(nep, 0.0, np.abs(y_life[idx_te] - ml_ep[rows_te, sip])))) - base_fq_mae)

                            # Within-dataset conditional permutation (zero cross-chemistry distortion!)
                            xt_c = X_tab_n[idx_te].copy()
                            for lv in np.unique(labs[idx_te]):
                                li = np.where(labs[idx_te] == lv)[0]
                                if len(li) > 1:
                                    xt_c[li[:, None], :, cols] = xt_c[rng_x.permutation(li)[:, None], :, cols]
                            ml_lc, ms_lc = lgbm.predict(xt_c)
                            ml_ec = 0.65 * ml_lc + 0.35 * ml_tcn_te
                            ms_ec = 0.35 * ms_lc + 0.65 * ms_tcn_te
                            disc = np.abs(ml_tcn_te - ml_lc)
                            sl_ec, ss_ec = predict_detached_scale(sc_ens, np.concatenate([xt_c, (disc / max(l_sd, 1e-4))[..., None]], axis=-1), l_sd, s_sd)
                            st_c = build_agent_state_matrix(xt_c, ml_ec, sl_ec, ms_ec, ss_ec, l_sd, s_sd, fp_mu, fp_sd, epistemic_disagree=disc)
                            sic, _, nec, _ = pol_fq20.decide(st_c, alive[idx_te], eol[idx_te])
                            d_c.append(float(np.mean(np.where(nec, 0.0, np.abs(y_life[idx_te] - ml_ec[rows_te, sic])))) - base_fq_mae)
                        g_glob[gname] = float(np.mean(d_g))
                        g_cond[gname] = float(np.mean(d_c))

                    # Sequence-branch (X_seq) permutation holding LightGBM fixed!
                    for gname, chs in feat_groups_seq.items():
                        d_s = []
                        for _ in range(3):
                            xs_p = X_seq_n[idx_te].copy()
                            xs_p[:, :, chs] = xs_p[rng_x.permutation(len(idx_te))][:, :, chs]
                            ml_tp, ms_tp, _ = predict_causal_moderntcn(tcn, tcn_st, xs_p)
                            ml_es = 0.65 * ml_lgb_te + 0.35 * ml_tp
                            ms_es = 0.35 * ms_lgb_te + 0.65 * ms_tp
                            diss = np.abs(ml_tp - ml_lgb_te)
                            sl_es, ss_es = predict_detached_scale(sc_ens, np.concatenate([X_tab_n[idx_te], (diss / max(l_sd, 1e-4))[..., None]], axis=-1), l_sd, s_sd)
                            st_s = build_agent_state_matrix(X_tab_n[idx_te], ml_es, sl_es, ms_es, ss_es, l_sd, s_sd, fp_mu, fp_sd, epistemic_disagree=diss)
                            sis, _, nes, _ = pol_fq20.decide(st_s, alive[idx_te], eol[idx_te])
                            d_s.append(float(np.mean(np.where(nes, 0.0, np.abs(y_life[idx_te] - ml_es[rows_te, sis])))) - base_fq_mae)
                        g_seq[gname] = float(np.mean(d_s))

                    xai_25_global.append(g_glob)
                    xai_25_within.append(g_cond)
                    xai_25_seq.append(g_seq)

                    # 7. X10: Full End-to-End Single-Thread CPU FittedQ Latency Breakdown (Fold 0, Seed 42, 200 cells + 20 warm-up!)
                    if f == 0 and s == cfg.SEEDS[0]:
                        tcn_cpu = tcn.to("cpu").eval()
                        sc_cpu = sc_ens.to("cpu").eval()
                        x_raw_seq_1 = X_seq[idx_te[:1]]
                        cv_1 = d["int_cyc_valid"][idx_te[:1]]
                        mt_1 = d["int_m_t_seq"][idx_te[:1]]
                        al_1 = alive[idx_te[:1]]
                        eol_1 = eol[idx_te[:1]]

                        t_feat, t_dual, t_scale, t_ctrl, t_e2e = [], [], [], [], []
                        try:
                            torch.set_num_threads(1)
                            for it_l in range(220):
                                t0_e = time.perf_counter()
                                xtab_1 = extract_causal_checkpoint_features(x_raw_seq_1, cv_1, mt_1, cfg.CHECKPOINTS)
                                xseq_n1 = std_seq.transform(x_raw_seq_1)
                                xtab_n1 = std_tab.transform(xtab_1)
                                t1_e = time.perf_counter()

                                with torch.no_grad():
                                    ml_t1, ms_t1, _ = tcn_cpu(torch.from_numpy(xseq_n1).float())
                                ml_t1_np = ml_t1.numpy() * tcn_st["l_sd"] + tcn_st["l_mu"]
                                ms_t1_np = ms_t1.numpy() * tcn_st["s_sd"] + tcn_st["s_mu"]
                                ml_l1_np, ms_l1_np = lgbm.predict(xtab_n1)
                                ml_e1 = 0.65 * ml_l1_np + 0.35 * ml_t1_np
                                ms_e1 = 0.35 * ms_l1_np + 0.65 * ms_t1_np
                                dis_1 = np.abs(ml_t1_np - ml_l1_np)
                                t2_e = time.perf_counter()

                                sf_1 = np.concatenate([xtab_n1, (dis_1 / max(l_sd, 1e-4))[..., None]], axis=-1)
                                with torch.no_grad():
                                    sl_1, ss_1 = sc_cpu(torch.from_numpy(sf_1).float())
                                sl_1_np = np.maximum(sl_1.numpy() * max(l_sd, 1e-4), 1e-3)
                                ss_1_np = np.maximum(ss_1.numpy() * max(s_sd, 1.0), 1e-3)
                                t3_e = time.perf_counter()

                                st_1 = build_agent_state_matrix(xtab_n1, ml_e1, sl_1_np, ms_e1, ss_1_np, l_sd, s_sd, fp_mu, fp_sd, epistemic_disagree=dis_1)
                                si_1, _, _, _ = pol_fq20.decide(st_1, al_1, eol_1)
                                _ = (ml_e1[0, si_1[0]] - cp_any.q_life_ * sl_1_np[0, si_1[0]], ml_e1[0, si_1[0]] + cp_any.q_life_ * sl_1_np[0, si_1[0]])
                                t4_e = time.perf_counter()

                                if it_l >= 20:
                                    t_feat.append((t1_e - t0_e) * 1000.0)
                                    t_dual.append((t2_e - t1_e) * 1000.0)
                                    t_scale.append((t3_e - t2_e) * 1000.0)
                                    t_ctrl.append((t4_e - t3_e) * 1000.0)
                                    t_e2e.append((t4_e - t0_e) * 1000.0)
                        finally:
                            torch.set_num_threads(int(hw_guard._N_THREADS))

                        def _lat_stats(arr):
                            a = np.asarray(arr, dtype=np.float64)
                            return {"mean_ms": round(float(np.mean(a)), 3), "p50_ms": round(float(np.percentile(a, 50)), 3), "p95_ms": round(float(np.percentile(a, 95)), 3)}

                        latency_report = {
                            "n_warmup": 20,
                            "n_timed_runs": 200,
                            "threads": 1,
                            "scope": "Full single-cell end-to-end FittedQ path across all 8 checkpoints (feature extraction + standardization + CausalModernTCN + 8-cp LightGBM + DetachedNeuralScaleHead + FittedQ + conformal interval)",
                            "feature_extraction_and_norm": _lat_stats(t_feat),
                            "dual_engine_tcn_plus_lgb": _lat_stats(t_dual),
                            "detached_scale_mlp": _lat_stats(t_scale),
                            "fittedq_decision_and_cp": _lat_stats(t_ctrl),
                            "full_end_to_end_fittedq": _lat_stats(t_e2e),
                        }
                        print("X10 End-to-End FittedQ CPU Latency:", latency_report["full_end_to_end_fittedq"], flush=True)

                unit_recs.append({
                    "fold": f,
                    "seed": s,
                    "idx_te": idx_te,
                    "lam20": lam20,
                    "dev_cyc_fq20": dev_cyc_fq20,
                    "lam30": lam30,
                    "dev_cyc_fq30": dev_cyc_fq30,
                    "thr20": thr20,
                    "dev_cyc_sv20": dev_cyc_sv20,
                    "fq20_cals": fq20_cals,
                    "fq30_cals": fq30_cals,
                    "sv20_cals": sv20_cals,
                    "fixed_k": fixed_k_eval,
                    "common_soh": common_soh,
                    "state_abls": state_abls,
                    "fusion_sens": fusion_sens,
                    "ext": ext_unit,
                })

                if tcn is not None:
                    del tcn, lgbm, sc_ens
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        # ---------------- Aggregate Regime across 25 units ----------------
        def avg_metric_dict(dicts: List[dict]) -> dict:
            scalar_keys = [
                k for k, v in dicts[0].items()
                if isinstance(v, (int, float)) and not isinstance(v, bool)
            ]
            out_d = {k: round(float(np.mean([x[k] for x in dicts])), 4) for k in scalar_keys}
            if dicts[0].get("common_accepted_winkler90") is not None:
                vals = [x["common_accepted_winkler90"] for x in dicts if x["common_accepted_winkler90"] is not None]
                out_d["common_accepted_winkler90"] = round(float(np.mean(vals)), 4) if vals else None
            # Aggregate per-lab
            if "per_lab" in dicts[0]:
                pl = {}
                for lv in dicts[0]["per_lab"].keys():
                    pl_keys = [k for k in dicts[0]["per_lab"][lv].keys() if isinstance(dicts[0]["per_lab"][lv][k], (int, float))]
                    pl[lv] = {k: round(float(np.mean([x["per_lab"][lv][k] for x in dicts])), 3) for k in pl_keys}
                out_d["per_lab"] = pl
            return out_d

        # Seed-averaged cell-level paired bootstrap for frozen FittedQ <=20c vs Fixed-K=20, Random Stop, etc.
        def seed_avg_vecs(getter):
            fold_v, fold_cl = [], []
            for f in range(5):
                uf = [u for u in unit_recs if u["fold"] == f]
                mat = np.stack([np.asarray(getter(u), dtype=np.float64) for u in uf], axis=0)
                fold_v.append(np.mean(mat, axis=0))
                if use_grp:
                    fold_cl.append(groups[uf[0]["idx_te"]])
            return np.concatenate(fold_v), (np.concatenate(fold_cl) if use_grp else None)

        err_fq20, cl_ids = seed_avg_vecs(lambda u: u["fq20_cals"]["anytime_valid_cp"]["err_logl_vec"])
        err_sv20, _ = seed_avg_vecs(lambda u: u["sv20_cals"]["anytime_valid_cp"]["err_logl_vec"])
        err_fk20, _ = seed_avg_vecs(lambda u: u["fixed_k"]["K20_dedicated_cp"]["err_logl_vec"])
        err_rand, _ = seed_avg_vecs(lambda u: u["state_abls"]["matched_dist_random_stop"]["err_logl_vec"])
        err_fq30, _ = seed_avg_vecs(lambda u: u["fq30_cals"]["anytime_valid_cp"]["err_logl_vec"])
        err_fk30, _ = seed_avg_vecs(lambda u: u["fixed_k"]["K30_dedicated_cp"]["err_logl_vec"])

        # Fold-level actual outer-test mean cycles & over-budget count (X03!)
        fq20_fold_cycs = [float(np.mean([u["fq20_cals"]["anytime_valid_cp"]["mean_cycles"] for u in unit_recs if u["fold"] == f])) for f in range(5)]
        fq30_fold_cycs = [float(np.mean([u["fq30_cals"]["anytime_valid_cp"]["mean_cycles"] for u in unit_recs if u["fold"] == f])) for f in range(5)]
        sv20_fold_cycs = [float(np.mean([u["sv20_cals"]["anytime_valid_cp"]["mean_cycles"] for u in unit_recs if u["fold"] == f])) for f in range(5)]

        # Equal-MAE channel-hour savings vs Fixed-ENS (X10!)
        pts_hr_fixed = [
            (
                float(np.mean([u["fixed_k"][f"K{cp}_dedicated_cp"]["mean_hours"] for u in unit_recs])),
                float(np.mean([u["fixed_k"][f"K{cp}_dedicated_cp"]["logL_mae"] for u in unit_recs])),
            )
            for cp in cfg.CHECKPOINTS
        ]
        pts_cyc_fixed = [
            (
                float(np.mean([u["fixed_k"][f"K{cp}_dedicated_cp"]["mean_cycles"] for u in unit_recs])),
                float(np.mean([u["fixed_k"][f"K{cp}_dedicated_cp"]["logL_mae"] for u in unit_recs])),
            )
            for cp in cfg.CHECKPOINTS
        ]
        fq20_agg_any = avg_metric_dict([u["fq20_cals"]["anytime_valid_cp"] for u in unit_recs])
        eq_hr_ens = interpolate_inverse_frontier(pts_hr_fixed, fq20_agg_any["logL_mae"])
        eq_cyc_ens = interpolate_inverse_frontier(pts_cyc_fixed, fq20_agg_any["logL_mae"])

        # Width comparison vs Policy-Specific CP & Bonferroni (NB paired fold t-test)
        nb_w_any_vs_pol = nadeau_bengio_ttest([
            float(np.mean([u["fq20_cals"]["anytime_valid_cp"]["w90_life_logL"] - u["fq20_cals"]["policy_specific_cp"]["w90_life_logL"] for u in unit_recs if u["fold"] == f]))
            for f in range(5)
        ])
        nb_w_bon_vs_any = nadeau_bengio_ttest([
            float(np.mean([u["fq20_cals"]["bonferroni_8cp"]["w90_life_logL"] - u["fq20_cals"]["anytime_valid_cp"]["w90_life_logL"] for u in unit_recs if u["fold"] == f]))
            for f in range(5)
        ])

        reg_summary = {
            "x03_frozen_dev_budget_audit": {
                "fittedq_cap20": {
                    "selected_lambdas_median": round(float(np.median([u["lam20"] for u in unit_recs])), 3),
                    "dev_oof_mean_cycles": round(float(np.mean([u["dev_cyc_fq20"] for u in unit_recs])), 3),
                    "outer_test_fold_cycles": [round(x, 2) for x in fq20_fold_cycs],
                    "outer_test_mean_cycles": round(float(np.mean(fq20_fold_cycs)), 3),
                    "outer_test_fold_sd_cycles": round(float(np.std(fq20_fold_cycs, ddof=1)), 3),
                    "over_budget_folds_gt20": int(sum(1 for x in fq20_fold_cycs if x > 20.0)),
                    "over_budget_units_gt20": int(sum(1 for u in unit_recs if u["fq20_cals"]["anytime_valid_cp"]["mean_cycles"] > 20.0)),
                },
                "fittedq_cap30": {
                    "selected_lambdas_median": round(float(np.median([u["lam30"] for u in unit_recs])), 3),
                    "dev_oof_mean_cycles": round(float(np.mean([u["dev_cyc_fq30"] for u in unit_recs])), 3),
                    "outer_test_fold_cycles": [round(x, 2) for x in fq30_fold_cycs],
                    "outer_test_mean_cycles": round(float(np.mean(fq30_fold_cycs)), 3),
                    "over_budget_folds_gt30": int(sum(1 for x in fq30_fold_cycs if x > 30.0)),
                },
                "simplex_cap20": {
                    "selected_thrs_median": round(float(np.median([u["thr20"] for u in unit_recs])), 3),
                    "dev_oof_mean_cycles": round(float(np.mean([u["dev_cyc_sv20"] for u in unit_recs])), 3),
                    "outer_test_fold_cycles": [round(x, 2) for x in sv20_fold_cycs],
                    "outer_test_mean_cycles": round(float(np.mean(sv20_fold_cycs)), 3),
                    "over_budget_folds_gt20": int(sum(1 for x in sv20_fold_cycs if x > 20.0)),
                },
            },
            "x04_x05_fittedq_frozen20_calibrators": {
                cal_k: avg_metric_dict([u["fq20_cals"][cal_k] for u in unit_recs])
                for cal_k in ("marginal_cp", "policy_specific_cp", "anytime_valid_cp", "mondrian_anytime", "bonferroni_8cp")
            },
            "x04_x05_fittedq_frozen30_calibrators": {
                cal_k: avg_metric_dict([u["fq30_cals"][cal_k] for u in unit_recs])
                for cal_k in ("marginal_cp", "policy_specific_cp", "anytime_valid_cp", "mondrian_anytime", "bonferroni_8cp")
            },
            "x05_simplex_frozen20_calibrators": {
                cal_k: avg_metric_dict([u["sv20_cals"][cal_k] for u in unit_recs])
                for cal_k in ("marginal_cp", "policy_specific_cp", "anytime_valid_cp", "mondrian_anytime", "bonferroni_8cp")
            },
            "x05_fixed_ens_dedicated_vs_shared_cp": {
                k: avg_metric_dict([u["fixed_k"][k] for u in unit_recs])
                for k in ("K10_dedicated_cp", "K20_dedicated_cp", "K20_shared_anytime_cp", "K30_dedicated_cp", "K30_shared_anytime_cp")
            },
            "x05_width_nb_tests_fittedq20": {
                "anytime_minus_policy_specific": nb_w_any_vs_pol,
                "bonferroni_minus_anytime": nb_w_bon_vs_any,
            },
            "x06_common_horizon_soh": {
                k: round(float(np.mean([u["common_soh"][k] for u in unit_recs])), 4)
                for k in unit_recs[0]["common_soh"].keys()
            },
            "x08_paired_bootstrap_95ci": {
                "fq20_frozen_vs_fixed_ens_K20": paired_bootstrap_ci_and_p(err_fq20, err_fk20, cl_ids, 10000, 2026),
                "sv20_frozen_vs_fixed_ens_K20": paired_bootstrap_ci_and_p(err_sv20, err_fk20, cl_ids, 10000, 2026),
                "fq20_frozen_vs_matched_random_stop": paired_bootstrap_ci_and_p(err_fq20, err_rand, cl_ids, 10000, 2026),
                "fq30_frozen_vs_fixed_ens_K30": paired_bootstrap_ci_and_p(err_fq30, err_fk30, cl_ids, 10000, 2026),
            },
            "x09_state_and_random_ablations": {
                k: {
                    mk: round(float(np.mean([u["state_abls"][k][mk] for u in unit_recs])), 5)
                    for mk in unit_recs[0]["state_abls"][k].keys() if mk != "err_logl_vec"
                }
                for k in unit_recs[0]["state_abls"].keys()
            },
            "x09_fusion_weight_sensitivity": {
                k: {
                    mk: round(float(np.mean([u["fusion_sens"][k][mk] for u in unit_recs])), 5)
                    for mk in unit_recs[0]["fusion_sens"][k].keys()
                }
                for k in unit_recs[0]["fusion_sens"].keys()
            },
            "x10_channel_hours_vs_cycles": {
                "fq20_mean_cycles": fq20_agg_any["mean_cycles"],
                "fq20_mean_hours": fq20_agg_any["mean_hours"],
                "fq20_p50_p90_p95_hours": [fq20_agg_any["p50_hours"], fq20_agg_any["p90_hours"], fq20_agg_any["p95_hours"]],
                "fixed_ens_K20_mean_hours": round(float(np.mean([u["fixed_k"]["K20_dedicated_cp"]["mean_hours"] for u in unit_recs])), 3),
                "fixed_ens_K20_p50_p90_p95_hours": [
                    round(float(np.mean([u["fixed_k"]["K20_dedicated_cp"]["p50_hours"] for u in unit_recs])), 2),
                    round(float(np.mean([u["fixed_k"]["K20_dedicated_cp"]["p90_hours"] for u in unit_recs])), 2),
                    round(float(np.mean([u["fixed_k"]["K20_dedicated_cp"]["p95_hours"] for u in unit_recs])), 2),
                ],
                "equal_mae_fixed_ens_cycles": round(eq_cyc_ens, 2),
                "equal_mae_cycle_savings_vs_ens_pct": round((eq_cyc_ens - fq20_agg_any["mean_cycles"]) / max(eq_cyc_ens, 1e-6) * 100.0, 2),
                "equal_mae_fixed_ens_hours": round(eq_hr_ens, 2),
                "equal_mae_hour_savings_vs_ens_pct": round((eq_hr_ens - fq20_agg_any["mean_hours"]) / max(eq_hr_ens, 1e-6) * 100.0, 2),
            },
        }

        if run_ext_xai:
            # Aggregate external zero-contact for FittedQ, SimplexVoI, and LLM!
            e_list = [u["ext"] for u in unit_recs]
            ext_agg = {
                "wcp_abstention_decomp": {
                    "mass_fail_pct": round(float(np.mean([e["wcp_abstention_decomp"]["mass_fail_pct"] for e in e_list])), 2),
                    "ess_only_fail_pct": round(float(np.mean([e["wcp_abstention_decomp"]["ess_only_fail_pct"] for e in e_list])), 2),
                    "total_abstained_pct": round(float(np.mean([e["wcp_abstention_decomp"]["total_abstained_pct"] for e in e_list])), 2),
                    "per_lab_abstained_pct": {
                        lv: round(float(np.mean([e["wcp_abstention_decomp"]["per_lab_abstained_pct"][lv] for e in e_list])), 2)
                        for lv in cfg.EXTERNAL_LABS
                    },
                    "per_lab_mass_fail_pct": {
                        lv: round(float(np.mean([e["wcp_abstention_decomp"]["per_lab_mass_fail_pct"][lv] for e in e_list])), 2)
                        for lv in cfg.EXTERNAL_LABS
                    },
                    "per_lab_ess_only_fail_pct": {
                        lv: round(float(np.mean([e["wcp_abstention_decomp"]["per_lab_ess_only_fail_pct"][lv] for e in e_list])), 2)
                        for lv in cfg.EXTERNAL_LABS
                    },
                },
                "fq20_global_cp": avg_metric_dict([e["fq20_global_cp"] for e in e_list]),
                "fq20_wcp": avg_metric_dict([e["fq20_wcp"] for e in e_list]),
                "fq20_policy_cp": avg_metric_dict([e["fq20_policy_cp"] for e in e_list]),
                "fq_sweep_wcp": {
                    str(lam_e): avg_metric_dict([e["fq_sweep_wcp"][str(lam_e)] for e in e_list])
                    for lam_e in FQ_LAMBDAS_9
                },
                "sv20_wcp": avg_metric_dict([e["sv20_wcp"] for e in e_list]),
                "sv38_global_cp": avg_metric_dict([e["sv38_global_cp"] for e in e_list]),
                "sv38_wcp": avg_metric_dict([e["sv38_wcp"] for e in e_list]),
                "sv90_wcp": avg_metric_dict([e["sv90_wcp"] for e in e_list]),
                "sv32_wcp": avg_metric_dict([e["sv32_wcp"] for e in e_list]),
                "llm_wcp": avg_metric_dict([e["llm_wcp"] for e in e_list]),
                "calb_0c_sensitivity": {
                    k: round(float(np.mean([e["calb_0c_sensitivity"][k] for e in e_list])), 4)
                    for k in e_list[0]["calb_0c_sensitivity"].keys()
                },
            }
            # X12 Paired cell-level bootstrap 95% CI on external 183 cells (averaged across 25 models)
            err_llm_ext = np.mean(np.stack([e["llm_wcp"]["err_logl_vec"] for e in e_list], axis=0), axis=0)
            err_sv38_ext = np.mean(np.stack([e["sv38_wcp"]["err_logl_vec"] for e in e_list], axis=0), axis=0)
            err_sv90_ext = np.mean(np.stack([e["sv90_wcp"]["err_logl_vec"] for e in e_list], axis=0), axis=0)
            err_sv32_ext = np.mean(np.stack([e["sv32_wcp"]["err_logl_vec"] for e in e_list], axis=0), axis=0)
            err_fq20_ext = np.mean(np.stack([e["fq20_wcp"]["err_logl_vec"] for e in e_list], axis=0), axis=0)
            ext_agg["x12_paired_bootstrap_95ci"] = {
                "llm_vs_sv38": paired_bootstrap_ci_and_p(err_llm_ext, err_sv38_ext, None, 10000, 2026),
                "llm_vs_sv32": paired_bootstrap_ci_and_p(err_llm_ext, err_sv32_ext, None, 10000, 2026),
                "llm_vs_sv90_exploratory": paired_bootstrap_ci_and_p(err_llm_ext, err_sv90_ext, None, 10000, 2026),
                "fq20_frozen_vs_sv38": paired_bootstrap_ci_and_p(err_fq20_ext, err_sv38_ext, None, 10000, 2026),
            }
            reg_summary["x04_x07_x12_external_6lab"] = ext_agg

        final_out[rname] = reg_summary

    # X09 Proposition 1 Raw-vs-Invariant Representation Ablation
    print("\nRunning X09 Proposition 1 Representation Ablation (5-fold CV)...", flush=True)
    final_out["x09_prop1_representation_ablation"] = run_prop1_raw_ablation(d)
    print("  Prop1 Ablation:", final_out["x09_prop1_representation_ablation"], flush=True)

    # X08 Exact 7-family Holm-adjusted nAUC p-values from Stage 4 results
    auc_holm = {}
    for reg in ("cv_7lab", "group_5lab"):
        raw7 = {
            k: s4[reg]["nb_pareto_auc_tests"][f"active_ens_fittedq_vs_fixed_{k}"]["p_value"]
            for k in ("ens", "lgb", "xgb", "resmlp", "tcn", "xlstm", "gru")
        }
        auc_holm[reg] = {"raw": raw7, "holm_7family": holm_bonferroni(raw7)}
    final_out["x08_nauc_holm_7family"] = auc_holm

    # X11 Multi-fold x Multi-seed XAI Summary (25 CV units)
    def _agg_xai(lst):
        out = {}
        for k in lst[0].keys():
            vals = [x[k] for x in lst]
            out[k] = {"mean": round(float(np.mean(vals)), 5), "std": round(float(np.std(vals, ddof=1)), 5)}
        return out

    final_out["x11_multifold_xai_25units"] = {
        "tabular_global_perm_fittedq20": _agg_xai(xai_25_global),
        "tabular_within_dataset_cond_perm_fittedq20": _agg_xai(xai_25_within),
        "sequence_branch_perm_fittedq20": _agg_xai(xai_25_seq),
    }
    final_out["x10_end_to_end_cpu_latency"] = latency_report
    final_out["elapsed_sec"] = round(time.monotonic() - t_start, 1)
    final_out["hw_guard"] = GUARD.summary_dict()

    out_path = cfg.RESULTS_DIR / "stage6_revision_experiments.json"
    out_path.write_text(json.dumps(final_out, indent=2, allow_nan=False), encoding="utf-8")
    print(f"\nALL X03-X12 REVISION EXPERIMENTS COMPLETE in {final_out['elapsed_sec']}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
