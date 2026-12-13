"""Cost-Gain Sequential Stopping Agent (ActiveBatt-Agent) with Backward-Induction Fitted-Q
and Escalation Tool Routing. Strictly fitted ONLY on train/val_es (zero contact with cal_cp!).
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

from typing import Dict, Optional, Sequence, Tuple
import numpy as np
from sklearn.linear_model import Ridge

from src import activebatt_config as cfg


def build_agent_state_matrix(
    X_tab: np.ndarray,
    mu_l: np.ndarray,
    sig_l: np.ndarray,
    mu_s: np.ndarray,
    sig_s: np.ndarray,
    l_sd: float,
    s_sd: float,
    tr_fp_mean: np.ndarray,
    tr_fp_std: np.ndarray,
    checkpoints: Sequence[int] = cfg.CHECKPOINTS,
    epistemic_disagree: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Construct strictly causal decision state vector s_t [N, M, D_state] at every checkpoint t_m.
    Reads ONLY quantities available at time t_m (never accesses future checkpoints or cal_cp!).
    """
    N, M, _ = X_tab.shape
    w_l = sig_l / max(l_sd, 1e-4)
    w_s = sig_s / max(s_sd, 1.0)
    w_comb = 0.75 * w_l + 0.25 * w_s  # normalized combined uncertainty width

    dw = np.zeros_like(w_comb)
    dw[:, 1:] = w_comb[:, :-1] - w_comb[:, 1:]  # positive when uncertainty is actively shrinking!

    dmu = np.zeros_like(mu_l)
    dmu[:, 1:] = np.abs(mu_l[:, 1:] - mu_l[:, :-1]) / max(l_sd, 1e-4)  # prediction stability!

    ep_dis = (
        np.asarray(epistemic_disagree, dtype=np.float32) / max(l_sd, 1e-4)
        if epistemic_disagree is not None
        else np.zeros_like(w_l)
    )

    # Key causal regime diagnostics from X_tab indices (see src/features.py):
    # idx 5=cum_fade, 8=slope_all, 17=reb_end, 18=reb_max, 20=noise_ratio, 39=vdl2_end, 44=mt_rate
    cum_fade = X_tab[:, :, 5]
    slope_all = X_tab[:, :, 8]
    reb_max = X_tab[:, :, 18]
    noise_ratio = X_tab[:, :, 20]
    vdl2_end = X_tab[:, :, 39]
    mt_rate = X_tab[:, :, 44]

    # Causal standardized distance from inner_train early distribution (OOD / shift detector)
    fp_slice = X_tab[:, :, [5, 8, 18, 20, 27, 39]]  # [N, M, 6]
    z_fp = (fp_slice - tr_fp_mean[None, :, :]) / np.maximum(tr_fp_std[None, :, :], 1e-4)
    mmd_dist = np.clip(np.sqrt(np.mean(z_fp * z_fp, axis=-1)), 0.0, 10.0)

    # Protocol-invariant, chemistry-invariant 7D Monotone Value-of-Information (VoI) state!
    # Every channel has a universal non-negative directional effect on continuation value:
    #   higher uncertainty / higher epistemic disagreement / prediction still drifting /
    #   uncertainty still actively shrinking / high empirical rebound / high OOD distance -> CONTINUE!
    dw_pos = np.maximum(dw, 0.0)
    state = np.stack(
        [
            w_l,
            w_s,
            ep_dis,
            dmu,
            dw_pos,
            reb_max,
            np.log1p(np.maximum(mmd_dist, 0.0)),
        ],
        axis=-1,
    ).astype(np.float32)
    return np.nan_to_num(state, nan=0.0, posinf=0.0, neginf=0.0)


def fit_train_fingerprint_stats(X_tab_tr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    fp = X_tab_tr[:, :, [5, 8, 18, 20, 27, 39]]  # [N_tr, M, 6]
    mu = np.mean(fp, axis=0)
    sd = np.std(fp, axis=0)
    sd = np.where(sd < 1e-6, 1.0, sd)
    return mu.astype(np.float32), sd.astype(np.float32)


class FittedQStopPolicy:
    """Backward-Induction Cost-Gain Optimal Stopping Agent (strictly fitted on val_es, ZERO cal_cp access!).

    Decides among:
      - STOP_AND_CERTIFY (action 0)
      - CONTINUE (action 1)
      - ESCALATE_AND_STOP (action 2: invoke heterogeneous ensemble tool before certifying)
    """

    def __init__(
        self,
        lambda_cost: float = 0.40,
        lambda_width: float = 0.25,
        lambda_esc: float = 0.015,
        ridge_alpha: float = 25.0,
        checkpoints: Sequence[int] = cfg.CHECKPOINTS,
        enable_escalate: bool = True,
    ) -> None:
        self.lambda_cost = float(lambda_cost)
        self.lambda_width = float(lambda_width)
        self.lambda_esc = float(lambda_esc)
        self.ridge_alpha = float(ridge_alpha)
        self.checkpoints = tuple(int(c) for c in checkpoints)
        self.enable_escalate = bool(enable_escalate)
        self.cont_models_: list[Optional[Ridge]] = []
        self.esc_models_: list[Optional[Ridge]] = []
        self.state_mean_: list[Optional[np.ndarray]] = []
        self.state_std_: list[Optional[np.ndarray]] = []

    def _norm_state(self, s: np.ndarray, m: int, fit: bool = False) -> np.ndarray:
        if fit:
            mu = np.mean(s, axis=0)
            sd = np.std(s, axis=0)
            sd = np.where(sd < 1e-6, 1.0, sd)
            self.state_mean_[m] = mu
            self.state_std_[m] = sd
        mu = self.state_mean_[m]
        sd = self.state_std_[m]
        assert mu is not None and sd is not None
        return np.clip((s - mu) / sd, -8.0, 8.0)

    def fit(
        self,
        states_va: np.ndarray,
        y_life_va: np.ndarray,
        eol_va: np.ndarray,
        mu_l_base_va: np.ndarray,
        sig_l_base_va: np.ndarray,
        y_soh_va: np.ndarray,
        mu_s_base_va: np.ndarray,
        sig_s_base_va: np.ndarray,
        m_soh_va: np.ndarray,
        alive_va: np.ndarray,
        l_sd: float,
        s_sd: float,
        mu_l_ens_va: Optional[np.ndarray] = None,
        sig_l_ens_va: Optional[np.ndarray] = None,
        mu_s_ens_va: Optional[np.ndarray] = None,
        sig_s_ens_va: Optional[np.ndarray] = None,
    ) -> "FittedQStopPolicy":
        N, M, _ = states_va.shape
        self.cont_models_ = [None] * M
        self.esc_models_ = [None] * M
        self.state_mean_ = [None] * M
        self.state_std_ = [None] * M

        # Compute exact stopping cost at each checkpoint m on val_es
        stop_cost = np.zeros((N, M), dtype=np.float64)
        esc_cost = np.full((N, M), np.inf, dtype=np.float64)

        for m, cp in enumerate(self.checkpoints):
            t_cost = self.lambda_cost * (float(cp) / float(cfg.T_MAX))
            err_l = np.abs(y_life_va - mu_l_base_va[:, m]) / max(l_sd, 1e-4)
            err_s = np.where(m_soh_va[:, m] > 0.5, np.abs(y_soh_va[:, m] - mu_s_base_va[:, m]) / max(s_sd, 1.0), 0.0)
            w_m = 0.7 * (sig_l_base_va[:, m] / max(l_sd, 1e-4)) + 0.3 * (sig_s_base_va[:, m] / max(s_sd, 1.0))
            stop_cost[:, m] = t_cost + (0.75 * err_l + 0.25 * err_s) + self.lambda_width * w_m

            if self.enable_escalate and mu_l_ens_va is not None and sig_l_ens_va is not None:
                e_l = np.abs(y_life_va - mu_l_ens_va[:, m]) / max(l_sd, 1e-4)
                e_s = (
                    np.where(m_soh_va[:, m] > 0.5, np.abs(y_soh_va[:, m] - mu_s_ens_va[:, m]) / max(s_sd, 1.0), 0.0)
                    if mu_s_ens_va is not None
                    else err_s
                )
                w_e = (
                    0.7 * (sig_l_ens_va[:, m] / max(l_sd, 1e-4))
                    + 0.3 * ((sig_s_ens_va[:, m] if sig_s_ens_va is not None else sig_s_base_va[:, m]) / max(s_sd, 1.0))
                )
                esc_cost[:, m] = t_cost + self.lambda_esc + (0.75 * e_l + 0.25 * e_s) + self.lambda_width * w_e

        # Optimal terminal value at final checkpoint M-1
        best_term = np.minimum(stop_cost, esc_cost)
        # If cell naturally died before checkpoint m, continuing to EOL costs lambda_cost*(L/T_max) with 0 error
        nat_eol_cost = self.lambda_cost * (np.minimum(eol_va, cfg.T_MAX).astype(np.float64) / float(cfg.T_MAX))
        V_next = np.where(alive_va[:, M - 1] > 0.5, best_term[:, M - 1], nat_eol_cost)

        # Fit escalation advantage at M-1 as well
        for m in range(M - 1, -1, -1):
            ok = alive_va[:, m] > 0.5
            if ok.sum() < 8:
                continue
            s_m = self._norm_state(states_va[ok, m, :], m, fit=True)

            # Learn escalation benefit = stop_cost - esc_cost (>0 means escalate beats base stop)
            if self.enable_escalate and np.isfinite(esc_cost[ok, m]).all():
                esc_adv = stop_cost[ok, m] - esc_cost[ok, m]
                reg_e = Ridge(alpha=self.ridge_alpha)
                reg_e.fit(s_m, esc_adv)
                self.esc_models_[m] = reg_e

            if m < M - 1:
                # Target: advantage of continuing over stopping now = best_term_now - V_next (>0 => CONTINUE!)
                # Non-negative weights (positive=True) enforce Protocol-Invariant Monotone VoI:
                # strictly generalizes heuristic_width_stop and prevents sign-flip overfitting on GroupKFold!
                cont_adv = best_term[ok, m] - V_next[ok]
                reg_c = Ridge(alpha=self.ridge_alpha, positive=True)
                reg_c.fit(s_m, cont_adv)
                self.cont_models_[m] = reg_c

                # Update V_next for step m-1 using predicted continuation choice
                pred_cont = reg_c.predict(s_m) > 0.0
                v_cur = best_term[:, m].copy()
                ok_idx = np.where(ok)[0]
                v_cur[ok_idx[pred_cont]] = V_next[ok_idx[pred_cont]]
                V_next = np.where(alive_va[:, m] > 0.5, v_cur, nat_eol_cost)
        return self

    def decide(
        self,
        states: np.ndarray,
        alive_mask: np.ndarray,
        eol_cycles: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Execute causal sequential stopping on test cells.
        Returns:
          - stop_cp_idx [N]: index m in 0..M-1 where cell stopped (or last alive cp if hit natural EOL)
          - stop_cycles [N]: exact physical cycle budget spent (tau_i, or exact eol_i if naturally hit EOL!)
          - hit_natural_eol [N]: bool, True if cell reached EOL while agent chose CONTINUE
          - escalated [N]: bool, True if agent chose ESCALATE tool at stopping time
        """
        N, M, _ = states.shape
        stop_cp_idx = np.zeros(N, dtype=np.int32)
        stop_cycles = np.zeros(N, dtype=np.int32)
        hit_nat_eol = np.zeros(N, dtype=bool)
        escalated = np.zeros(N, dtype=bool)

        for i in range(N):
            decided = False
            for m in range(M):
                if alive_mask[i, m] == 0:
                    # Cell died between previous checkpoint and checkpoint m!
                    stop_cp_idx[i] = max(0, m - 1)
                    stop_cycles[i] = int(eol_cycles[i])
                    hit_nat_eol[i] = True
                    escalated[i] = False
                    decided = True
                    break

                want_continue = False
                s_i = None
                if self.state_mean_[m] is not None:
                    s_i = self._norm_state(states[i : i + 1, m, :], m, fit=False)
                if m < M - 1 and self.cont_models_[m] is not None and s_i is not None:
                    want_continue = float(self.cont_models_[m].predict(s_i)[0]) > 0.0

                if not want_continue or m == M - 1:
                    stop_cp_idx[i] = m
                    stop_cycles[i] = int(self.checkpoints[m])
                    hit_nat_eol[i] = False
                    if self.enable_escalate and self.esc_models_[m] is not None and s_i is not None:
                        escalated[i] = float(self.esc_models_[m].predict(s_i)[0]) > 0.0
                    decided = True
                    break

            if not decided:
                stop_cp_idx[i] = M - 1
                stop_cycles[i] = int(self.checkpoints[M - 1])

        return stop_cp_idx, stop_cycles, hit_nat_eol, escalated


class SimplexVoIStopPolicy:
    """Protocol-Invariant Simplex-Constrained Monotone Value-of-Information (VoI) Stopping Agent.

    Learns a single shared non-negative simplex weight vector w in Delta^4 (sum w_j = 1, w_j >= 0)
    on `dev OOF` (ZERO cal_cp contact!) directly minimizing empirical Pareto Cost-MAE over [10, 50] cycles:
        R_VoI(s_t; w) = w_0*sig_L + w_1*sig_S + w_2*epistemic_disagree + w_3*dmu + w_4*rebound
    Strictly generalizes heuristic_width_stop (recovered at vertex w = [1, 0, 0, 0, 0]).
    Stopping rule: stop at first alive checkpoint m where R_VoI(s_{i,m}; w) <= threshold.
    """

    def __init__(self, checkpoints: Sequence[int] = cfg.CHECKPOINTS) -> None:
        self.checkpoints = tuple(int(c) for c in checkpoints)
        self.weights_: np.ndarray = np.array([1.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self.channel_scales_: np.ndarray = np.ones(5, dtype=np.float64)

    def score_matrix(self, states: np.ndarray) -> np.ndarray:
        """Compute scalar VoI risk score R_VoI [N, M] from first 5+1 protocol-invariant channels."""
        # states channels: [0=w_l, 1=w_s, 2=ep_dis, 3=dmu, 4=dw_pos, 5=reb_max, 6=log1p(mmd)]
        # Use [0=w_l, 1=w_s, 2=ep_dis, 3=dmu, 5=reb_max] normalized by dev median scales
        raw = states[:, :, [0, 1, 2, 3, 5]].astype(np.float64)
        scaled = raw / np.maximum(self.channel_scales_[None, None, :], 1e-4)
        return np.tensordot(scaled, self.weights_, axes=([-1], [0]))

    def _eval_w_auc(
        self,
        raw_scaled: np.ndarray,
        w: np.ndarray,
        abs_err_l: np.ndarray,
        alive: np.ndarray,
        eol: np.ndarray,
    ) -> float:
        R = np.tensordot(raw_scaled, w, axes=([-1], [0]))  # [N, M]
        N, M = R.shape
        cps_arr = np.asarray(self.checkpoints, dtype=np.float64)
        # Fast vectorized sweep over 12 quantile thresholds of R
        qs = np.percentile(R[alive > 0.5], np.linspace(12, 88, 12))
        pts = []
        for thr in qs:
            # First m where R <= thr or alive == 0
            stop_cond = (R <= thr) | (alive == 0)
            stop_cond[:, -1] = True
            first_m = np.argmax(stop_cond, axis=1)
            nat = alive[np.arange(N), first_m] == 0
            cyc = np.where(nat, np.minimum(eol, cfg.T_MAX), cps_arr[first_m])
            err = np.where(nat, 0.0, abs_err_l[np.arange(N), first_m])
            pts.append((float(np.mean(cyc)), float(np.mean(err))))
        pts.sort(key=lambda x: x[0])
        xs = np.array([p[0] for p in pts])
        ys = np.array([p[1] for p in pts])
        grid = np.linspace(12.0, 45.0, 67)
        vals = np.interp(grid, xs, ys)
        return float(np.mean(vals))

    def fit(
        self,
        states_dev: np.ndarray,
        y_life_dev: np.ndarray,
        eol_dev: np.ndarray,
        mu_l_dev: np.ndarray,
        alive_dev: np.ndarray,
        seed: int = 42,
    ) -> "SimplexVoIStopPolicy":
        raw = states_dev[:, :, [0, 1, 2, 3, 5]].astype(np.float64)
        ok_mask = alive_dev > 0.5
        # Normalize each channel by its dev RMS so simplex weights are directly comparable
        raw_rms = np.sqrt(np.mean(raw[ok_mask] ** 2, axis=0))
        active_ch = raw_rms >= 1e-4
        active_ch[0] = True
        scales = np.where(active_ch, raw_rms, 1.0)
        # Keep channel 0 (w_l) scale at 1.0 so threshold units match normalized sigma_L!
        scales = scales / max(scales[0], 1e-4)
        self.channel_scales_ = scales
        raw_scaled = raw / np.maximum(scales[None, None, :], 1e-4)
        abs_err_l = np.abs(y_life_dev[:, None] - mu_l_dev).astype(np.float64)

        # Candidate simplex vectors: always include vertex e_0 (pure heuristic_width_stop) + structured + Dirichlet grid
        def _mask_norm(w_vec: np.ndarray) -> np.ndarray:
            wm = np.where(active_ch, w_vec, 0.0)
            s = float(np.sum(wm))
            return wm / s if s > 1e-12 else np.array([1.0, 0.0, 0.0, 0.0, 0.0])

        cands = [
            _mask_norm(np.array([1.0, 0.0, 0.0, 0.0, 0.0])),
            _mask_norm(np.array([0.8, 0.0, 0.2, 0.0, 0.0])),
            _mask_norm(np.array([0.7, 0.1, 0.2, 0.0, 0.0])),
            _mask_norm(np.array([0.6, 0.1, 0.2, 0.1, 0.0])),
            _mask_norm(np.array([0.5, 0.1, 0.25, 0.1, 0.05])),
            _mask_norm(np.array([0.6, 0.0, 0.2, 0.15, 0.05])),
            _mask_norm(np.array([0.5, 0.0, 0.3, 0.15, 0.05])),
            _mask_norm(np.array([0.4, 0.1, 0.3, 0.15, 0.05])),
            _mask_norm(np.array([0.7, 0.0, 0.15, 0.1, 0.05])),
            _mask_norm(np.array([0.5, 0.2, 0.2, 0.1, 0.0])),
        ]
        rng = np.random.default_rng(seed + 555)
        for _ in range(90):
            w = _mask_norm(rng.dirichlet([2.5, 0.8, 1.5, 1.0, 0.6]))
            cands.append(w)

        best_w = cands[0]
        best_auc = self._eval_w_auc(raw_scaled, best_w, abs_err_l, alive_dev, eol_dev)
        # Require tiny shrinkage margin (>0.2% dev AUC improvement) to depart from parsimonious e_0
        for w in cands[1:]:
            auc = self._eval_w_auc(raw_scaled, w, abs_err_l, alive_dev, eol_dev)
            if auc < best_auc - 1e-4:
                best_auc = auc
                best_w = w
        self.weights_ = best_w / np.sum(best_w)
        return self

    def decide_at_threshold(
        self,
        states: np.ndarray,
        threshold: float,
        alive_mask: np.ndarray,
        eol_cycles: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        R = self.score_matrix(states)
        N, M = R.shape
        stop_idx = np.zeros(N, dtype=np.int32)
        stop_cyc = np.zeros(N, dtype=np.int32)
        nat_eol = np.zeros(N, dtype=bool)
        for i in range(N):
            for m in range(M):
                if alive_mask[i, m] == 0:
                    stop_idx[i] = max(0, m - 1)
                    stop_cyc[i] = int(eol_cycles[i])
                    nat_eol[i] = True
                    break
                if R[i, m] <= threshold or m == M - 1:
                    stop_idx[i] = m
                    stop_cyc[i] = int(self.checkpoints[m])
                    nat_eol[i] = False
                    break
        return stop_idx, stop_cyc, nat_eol


def heuristic_width_stop(
    sig_l: np.ndarray,
    l_sd: float,
    threshold: float,
    alive_mask: np.ndarray,
    eol_cycles: np.ndarray,
    checkpoints: Sequence[int] = cfg.CHECKPOINTS,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Simple width-threshold stopping baseline: stop as soon as sig_l/l_sd <= threshold."""
    N, M = sig_l.shape
    stop_idx = np.zeros(N, dtype=np.int32)
    stop_cyc = np.zeros(N, dtype=np.int32)
    nat_eol = np.zeros(N, dtype=bool)
    for i in range(N):
        for m in range(M):
            if alive_mask[i, m] == 0:
                stop_idx[i] = max(0, m - 1)
                stop_cyc[i] = int(eol_cycles[i])
                nat_eol[i] = True
                break
            if (sig_l[i, m] / max(l_sd, 1e-4)) <= threshold or m == M - 1:
                stop_idx[i] = m
                stop_cyc[i] = int(checkpoints[m])
                nat_eol[i] = False
                break
    return stop_idx, stop_cyc, nat_eol
