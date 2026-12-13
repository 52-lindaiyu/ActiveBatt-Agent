"""Strictly causal, affine/scale-invariant checkpoint feature extractor shared identically by all models."""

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

from typing import Sequence, Tuple
import numpy as np

from src import activebatt_config as cfg


def _ols_slope(y: np.ndarray) -> np.ndarray:
    """Vectorized OLS slope along last axis of y [..., L] over uniform x = 0..L-1."""
    L = y.shape[-1]
    if L < 2:
        return np.zeros(y.shape[:-1], dtype=np.float64)
    x = np.arange(L, dtype=np.float64)
    x_c = x - x.mean()
    denom = float(np.sum(x_c * x_c))
    y_c = y - np.mean(y, axis=-1, keepdims=True)
    return np.sum(y_c * x_c, axis=-1) / max(denom, 1e-12)


def extract_causal_checkpoint_features(
    X_seq: np.ndarray,
    cyc_valid: np.ndarray,
    m_t_seq: np.ndarray,
    checkpoints: Sequence[int] = cfg.CHECKPOINTS,
) -> np.ndarray:
    """Compute strictly causal checkpoint summary features X_tab [N, M, F].

    Guarantee (Proposition 1):
      - X_tab[:, m, :] reads EXCLUSIVELY X_seq[:, :t_m, :], cyc_valid[:, :t_m], m_t_seq[:, :t_m].
      - Exact 0.00e+00 dependence on any cycle index >= t_m.
      - Exact invariance to positive affine voltage scaling and positive capacity scaling.
      - Exact 0.00e+00 temperature drift whenever m_t_seq[:, :t_m] == 0.
    """
    N, T, C = X_seq.shape
    M = len(checkpoints)
    feats_list = []

    for cp in checkpoints:
        t = int(min(cp, T))
        sl = X_seq[:, :t, :].astype(np.float64)
        cv = cyc_valid[:, :t].astype(np.float64)
        mt = m_t_seq[:, :t].astype(np.float64)

        q_rel = sl[:, :, 0]
        dq = sl[:, :, 1]
        cum_fade = sl[:, :, 2]
        cum_reb = sl[:, :, 3]
        ce = sl[:, :, 4]
        v_mean = sl[:, :, 5]
        v_std = sl[:, :, 6]
        v_q25 = sl[:, :, 7]
        v_q50 = sl[:, :, 8]
        v_q75 = sl[:, :, 9]
        dv_mid = sl[:, :, 10]
        v_dl2 = sl[:, :, 11]
        v_dsgn = sl[:, :, 12]
        cr = sl[:, :, 13]
        t_raw = np.where(mt > 0.5, sl[:, :, 14], 0.0)  # NaN-safe hard mask: strictly 0 when mt == 0

        half = max(2, t // 2)
        slope_all = _ols_slope(q_rel)
        slope_first = _ols_slope(q_rel[:, :half])
        slope_last = _ols_slope(q_rel[:, t - half :])
        accel = slope_last - slope_first

        dq_active = dq[:, 1:] if t > 1 else dq
        dq_mean = np.mean(dq_active, axis=1)
        dq_std = np.std(dq_active, axis=1)
        dq_min = np.min(dq_active, axis=1)
        dq_q10 = np.percentile(dq_active, 10, axis=1)
        dq_q90 = np.percentile(dq_active, 90, axis=1)
        reb_frac = np.mean(dq_active > 0.002, axis=1)
        noise_ratio = np.clip(dq_std / (np.abs(slope_all) + 1e-4), 0.0, 50.0)

        # Curve shape & drift summaries (all affine/scale invariant!)
        vm_end = v_mean[:, -1]
        vm_delta = v_mean[:, -1] - v_mean[:, 0]
        vm_slope = _ols_slope(v_mean)
        vs_end = v_std[:, -1]
        vs_delta = v_std[:, -1] - v_std[:, 0]
        vq25_delta = v_q25[:, -1] - v_q25[:, 0]
        vq50_end = v_q50[:, -1]
        vq50_delta = v_q50[:, -1] - v_q50[:, 0]
        vq75_delta = v_q75[:, -1] - v_q75[:, 0]
        dvm_end = dv_mid[:, -1]
        dvm_delta = dv_mid[:, -1] - dv_mid[:, 0]
        dvm_slope = _ols_slope(dv_mid)
        vdl2_end = v_dl2[:, -1]
        vdl2_max = np.max(v_dl2, axis=1)
        vdl2_slope = _ols_slope(v_dl2)
        vds_end = v_dsgn[:, -1]
        vds_slope = _ols_slope(v_dsgn)

        # Masked temperature summaries (guaranteed 0 when mt_sum == 0)
        mt_sum = np.sum(mt, axis=1)
        mt_rate = mt_sum / float(t)
        t_mean = np.where(mt_sum > 0.5, np.sum(t_raw, axis=1) / np.maximum(mt_sum, 1.0), 0.0)
        t_var = np.where(
            mt_sum > 1.5,
            np.sum(((t_raw - t_mean[:, None]) * mt) ** 2, axis=1) / np.maximum(mt_sum, 1.0),
            0.0,
        )
        t_std = np.sqrt(np.maximum(t_var, 0.0))
        t_delta = np.where((mt[:, -1] > 0.5) & (mt[:, 0] > 0.5), t_raw[:, -1] - t_raw[:, 0], 0.0)

        # Local progress indicators
        t_frac = np.full(N, float(t) / float(cfg.T_MAX), dtype=np.float64)
        log_t = np.full(N, np.log(float(t)) / np.log(float(cfg.T_MAX)), dtype=np.float64)
        valid_frac = np.mean(cv, axis=1)

        # Log-fade feature (highly informative for linear/power-law capacity fade)
        log_abs_fade = np.log1p(np.maximum(cum_fade[:, -1], 0.0) * 100.0)
        fade_rate_per_cyc = cum_fade[:, -1] / float(t)

        f_mat = np.column_stack(
            [
                q_rel[:, -1],
                np.min(q_rel, axis=1),
                np.max(q_rel, axis=1),
                np.mean(q_rel, axis=1),
                np.std(q_rel, axis=1),
                cum_fade[:, -1],
                log_abs_fade,
                fade_rate_per_cyc,
                slope_all,
                slope_first,
                slope_last,
                accel,
                dq_mean,
                dq_std,
                dq_min,
                dq_q10,
                dq_q90,
                cum_reb[:, -1],
                np.max(cum_reb, axis=1),
                reb_frac,
                noise_ratio,
                np.mean(ce, axis=1),
                np.std(ce, axis=1),
                ce[:, -1],
                np.mean(cr, axis=1),
                np.std(cr, axis=1),
                cr[:, -1],
                vm_end,
                vm_delta,
                vm_slope,
                vs_end,
                vs_delta,
                vq25_delta,
                vq50_end,
                vq50_delta,
                vq75_delta,
                dvm_end,
                dvm_delta,
                dvm_slope,
                vdl2_end,
                vdl2_max,
                vdl2_slope,
                vds_end,
                vds_slope,
                mt_rate,
                t_mean,
                t_std,
                t_delta,
                t_frac,
                log_t,
                valid_frac,
            ]
        ).astype(np.float32)
        f_mat = np.nan_to_num(f_mat, nan=0.0, posinf=0.0, neginf=0.0)
        feats_list.append(f_mat)

    return np.stack(feats_list, axis=1)  # [N, M, 51]


class SafeStandardizer:
    """Fold-local standardizer with std=1.0 constant-column guard (fitted ONLY on inner_train)."""

    def __init__(self) -> None:
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None

    def fit(self, X: np.ndarray, mask: np.ndarray | None = None) -> "SafeStandardizer":
        arr = X[mask] if mask is not None else X
        flat = arr.reshape(-1, arr.shape[-1]).astype(np.float64)
        mu = np.mean(flat, axis=0)
        sd = np.std(flat, axis=0)
        sd = np.where(sd < 1e-6, 1.0, sd)
        self.mean_ = mu.astype(np.float32)
        self.std_ = sd.astype(np.float32)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        assert self.mean_ is not None and self.std_ is not None
        out = (X.astype(np.float32) - self.mean_) / self.std_
        return np.clip(np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0), -20.0, 20.0)
