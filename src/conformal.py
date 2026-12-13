"""Anytime-Valid Sequential Conformal Prediction (Theorem 2) and fair comparative calibrators.

Strictly calibrated ONLY on independent `cal_cp` cells with zero exposure during training or stopping-policy fitting.
"""

from __future__ import annotations

import sys

if "src.hw_guard" in sys.modules:
    sys.modules.setdefault("hw_guard", sys.modules["src.hw_guard"])
try:
    import hw_guard
except ModuleNotFoundError as exc:
    if exc.name != "hw_guard":
        raise
    from . import hw_guard
    sys.modules.setdefault("hw_guard", hw_guard)
sys.modules.setdefault("src.hw_guard", hw_guard)

import math
from typing import Dict, Optional, Tuple
import numpy as np


def finite_sample_quantile(scores: np.ndarray, alpha: float) -> float:
    """Exact finite-sample split-conformal quantile ceil((n+1)*(1-alpha))/n.
    Returns math.inf cleanly when n < ceil((1-alpha)/alpha) (zero silent clamping!).
    """
    s = np.asarray(scores, dtype=np.float64).ravel()
    s = s[np.isfinite(s)]
    n = len(s)
    if n == 0:
        return math.inf
    k = int(math.ceil((n + 1) * (1.0 - alpha)))
    if k > n:
        return math.inf
    if k <= 1:
        return float(np.min(s))
    s_sorted = np.sort(s)
    return float(s_sorted[k - 1])


def weighted_conformal_quantile(
    scores: np.ndarray,
    weights: np.ndarray,
    test_weight: float,
    alpha: float,
) -> float:
    """Exact Tibshirani et al. (NeurIPS 2019) weighted split-conformal quantile."""
    s = np.asarray(scores, dtype=np.float64).ravel()
    w = np.asarray(weights, dtype=np.float64).ravel()
    ok = np.isfinite(s) & np.isfinite(w) & (w >= 0.0)
    s, w = s[ok], w[ok]
    if len(s) == 0:
        return math.inf
    denom = float(np.sum(w)) + max(float(test_weight), 0.0)
    if denom <= 0.0:
        return math.inf
    order = np.argsort(s)
    s_ord = s[order]
    p_ord = w[order] / denom
    cdf = np.cumsum(p_ord)
    idx = int(np.searchsorted(cdf, (1.0 - alpha) - 1e-12, side="left"))
    if idx >= len(s_ord):
        return math.inf
    return float(s_ord[idx])


def compute_joint_checkpoint_scores(
    y_life: np.ndarray,
    mu_life: np.ndarray,
    sig_life: np.ndarray,
    y_soh: np.ndarray,
    mu_soh: np.ndarray,
    sig_soh: np.ndarray,
    m_soh: np.ndarray,
    alive_mask: np.ndarray,
    sigma_floor: float = 1e-3,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute per-checkpoint standardized nonconformity scores [N, M] for:
    - life score s_L(i, m)
    - future SOH score s_S(i, m) (0 when censored m_soh==0)
    - joint score s_joint(i, m) = max(s_L, m_soh * s_S) on alive checkpoints (nan if not alive).
    """
    sL = np.abs(y_life[:, None] - mu_life) / np.maximum(sig_life, sigma_floor)
    sS_raw = np.abs(y_soh - mu_soh) / np.maximum(sig_soh, sigma_floor)
    sS = np.where(m_soh > 0.5, sS_raw, 0.0)
    sJ = np.maximum(sL, sS)
    alive = alive_mask > 0.5
    sJ = np.where(alive, sJ, -1.0)
    return sL, sS, sJ


class AnytimeValidSeqCP:
    """Theorem 2: Trajectory-Supremum Anytime-Valid Sequential Conformal Calibrator.

    For every calibration cell j in cal_cp:
        S_j^{sup} = max_{t in T_j} s_j(t)
    Yields finite-sample stopping-time-safe threshold q_any guaranteeing:
        P(Y_test(tau) in C_tau(X_{1:tau})) >= P(forall t in T_test, Y_test(t) in C_t) >= 1 - alpha
    simultaneously for ANY data-dependent causal stopping time tau(X).
    """

    def __init__(self, alpha: float = 0.10, sigma_floor: float = 1e-3) -> None:
        self.alpha = float(alpha)
        self.sigma_floor = float(sigma_floor)
        self.q_global_: float = math.inf
        self.q_life_: float = math.inf
        self.q_soh_: float = math.inf
        self.q_mondrian_: Dict[str, float] = {}
        self.q_mondrian_life_: Dict[str, float] = {}
        self.cal_sup_scores_: np.ndarray | None = None
        self.cal_life_sup_scores_: np.ndarray | None = None
        self.cal_fingerprints_: np.ndarray | None = None

    def fit(
        self,
        y_life: np.ndarray,
        mu_life: np.ndarray,
        sig_life: np.ndarray,
        y_soh: np.ndarray,
        mu_soh: np.ndarray,
        sig_soh: np.ndarray,
        m_soh: np.ndarray,
        alive_mask: np.ndarray,
        labs: Optional[np.ndarray] = None,
        fingerprints: Optional[np.ndarray] = None,
    ) -> "AnytimeValidSeqCP":
        sL, sS, sJ = compute_joint_checkpoint_scores(
            y_life, mu_life, sig_life, y_soh, mu_soh, sig_soh, m_soh, alive_mask, self.sigma_floor
        )
        alive = alive_mask > 0.5
        sL_sup = np.max(np.where(alive, sL, -1.0), axis=1)
        has_soh = np.any((m_soh > 0.5) & alive, axis=1)
        sS_sup = np.max(np.where((m_soh > 0.5) & alive, sS, -1.0), axis=1)
        sJ_sup = np.max(sJ, axis=1)

        ok = sJ_sup >= 0.0
        self.cal_sup_scores_ = sJ_sup[ok].copy()
        self.cal_life_sup_scores_ = sL_sup[ok].copy()
        self.q_global_ = finite_sample_quantile(self.cal_sup_scores_, self.alpha)
        self.q_life_ = finite_sample_quantile(self.cal_life_sup_scores_, self.alpha)
        self.q_soh_ = finite_sample_quantile(sS_sup[has_soh & (sS_sup >= 0.0)], self.alpha)

        self.q_mondrian_ = {}
        self.q_mondrian_life_ = {}
        if labs is not None:
            for lv in np.unique(labs):
                m = (labs == lv) & ok
                self.q_mondrian_[str(lv)] = finite_sample_quantile(sJ_sup[m], self.alpha)
                self.q_mondrian_life_[str(lv)] = finite_sample_quantile(sL_sup[m], self.alpha)

        if fingerprints is not None:
            self.cal_fingerprints_ = fingerprints[ok].astype(np.float64).copy()
        return self

    def threshold_for_lab(self, lab: str, use_mondrian: bool = False) -> float:
        if not use_mondrian:
            return self.q_global_
        return self.q_mondrian_.get(str(lab), math.inf)

    def threshold_for_lab_life(self, lab: str, use_mondrian: bool = False) -> float:
        if not use_mondrian:
            return self.q_life_
        return self.q_mondrian_life_.get(str(lab), math.inf)

    def wcp_threshold(self, query_fp: np.ndarray, bandwidth: float = 2.5, n_eff_min: float = 9.0) -> Tuple[float, float, float]:
        """Covariate-shift weighted conformal thresholds (q_joint, q_life, N_eff)."""
        if self.cal_sup_scores_ is None or self.cal_life_sup_scores_ is None or self.cal_fingerprints_ is None:
            n_cal = float(len(self.cal_sup_scores_)) if self.cal_sup_scores_ is not None else 0.0
            return self.q_global_, self.q_life_, n_cal
        diffs = self.cal_fingerprints_ - query_fp[None, :]
        d2 = np.mean(diffs * diffs, axis=1)
        w = np.exp(-0.5 * d2 / max(bandwidth * bandwidth, 1e-6))
        w_sum = float(np.sum(w))
        w_sq = float(np.sum(w * w))
        n_eff = (w_sum * w_sum) / max(w_sq, 1e-12) if w_sum > 0 else 0.0
        if n_eff < n_eff_min:
            return math.inf, math.inf, n_eff
        q_joint = weighted_conformal_quantile(self.cal_sup_scores_, w, test_weight=1.0, alpha=self.alpha)
        q_life = weighted_conformal_quantile(self.cal_life_sup_scores_, w, test_weight=1.0, alpha=self.alpha)
        return q_joint, q_life, n_eff


class MarginalSplitCP:
    """Naive checkpoint-marginal Split-CP baseline (calibrates each t independently -> suffers
    selection-induced undercoverage under dynamic stopping!)."""

    def __init__(self, alpha: float = 0.10, sigma_floor: float = 1e-3) -> None:
        self.alpha = float(alpha)
        self.sigma_floor = float(sigma_floor)
        self.q_by_cp_: np.ndarray | None = None

    def fit(
        self,
        y_life: np.ndarray,
        mu_life: np.ndarray,
        sig_life: np.ndarray,
        y_soh: np.ndarray,
        mu_soh: np.ndarray,
        sig_soh: np.ndarray,
        m_soh: np.ndarray,
        alive_mask: np.ndarray,
    ) -> "MarginalSplitCP":
        _, _, sJ = compute_joint_checkpoint_scores(
            y_life, mu_life, sig_life, y_soh, mu_soh, sig_soh, m_soh, alive_mask, self.sigma_floor
        )
        M = sJ.shape[1]
        qs = np.empty(M, dtype=np.float64)
        for m in range(M):
            vals = sJ[:, m]
            qs[m] = finite_sample_quantile(vals[vals >= 0.0], self.alpha)
        self.q_by_cp_ = qs
        return self


class BonferroniSeqCP:
    """Conservative M-fold Bonferroni horizon-corrected CP baseline (alpha_bonf = alpha / M)."""

    def __init__(self, alpha: float = 0.10, sigma_floor: float = 1e-3) -> None:
        self.alpha = float(alpha)
        self.sigma_floor = float(sigma_floor)
        self.q_by_cp_: np.ndarray | None = None

    def fit(
        self,
        y_life: np.ndarray,
        mu_life: np.ndarray,
        sig_life: np.ndarray,
        y_soh: np.ndarray,
        mu_soh: np.ndarray,
        sig_soh: np.ndarray,
        m_soh: np.ndarray,
        alive_mask: np.ndarray,
    ) -> "BonferroniSeqCP":
        _, _, sJ = compute_joint_checkpoint_scores(
            y_life, mu_life, sig_life, y_soh, mu_soh, sig_soh, m_soh, alive_mask, self.sigma_floor
        )
        M = sJ.shape[1]
        alpha_b = self.alpha / float(M)
        qs = np.empty(M, dtype=np.float64)
        for m in range(M):
            vals = sJ[:, m]
            qs[m] = finite_sample_quantile(vals[vals >= 0.0], alpha_b)
        self.q_by_cp_ = qs
        return self
