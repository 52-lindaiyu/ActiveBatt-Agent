"""Additional 100% fair symmetric baselines for Stage 4 full 5-fold x 5-seed publication benchmark:
- XGBoostCheckpointForecaster (tabular GBDT generation)
- CausalResMLP (tabular deep baseline)
- CausalBiGRU -> strictly causal Unidirectional GRU (classic recurrent sequence baseline, fp32 safe)
- CausalXLSTM (NeurIPS 2024 exponential-gated recurrent sequence baseline)
All strictly causal (zero future lookahead), trained on identical inner_train with val_es early stopping!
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
import os
from typing import Dict, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import xgboost as xgb

from src import activebatt_config as cfg


class XGBoostCheckpointForecaster:
    """100% Fair Symmetric XGBoost Baseline on identical causal X_tab checkpoint features."""

    def __init__(self, seed: int = 42, n_checkpoints: int = len(cfg.CHECKPOINTS)) -> None:
        self.seed = seed
        self.n_checkpoints = n_checkpoints
        self.models_l_: list[xgb.XGBRegressor] = []
        self.models_s_: list[xgb.XGBRegressor | None] = []
        self.l_mu_: float = 0.0
        self.l_sd_: float = 1.0
        self.s_mu_: float = 90.0
        self.s_sd_: float = 10.0

    def fit(
        self,
        X_tab_tr: np.ndarray,
        y_life_tr: np.ndarray,
        y_soh_tr: np.ndarray,
        m_soh_tr: np.ndarray,
        alive_tr: np.ndarray,
        X_tab_va: np.ndarray,
        y_life_va: np.ndarray,
        y_soh_va: np.ndarray,
        m_soh_va: np.ndarray,
        alive_va: np.ndarray,
    ) -> "XGBoostCheckpointForecaster":
        # Strictly inner-train target standardization + base_score=0.0 prevents Pseudo-Huber Hessian collapse
        # across XGBoost 1.x/2.x/3.x and gives exact 1.0 SD Huber parity with LightGBM & neural models!
        self.l_mu_ = float(np.mean(y_life_tr))
        self.l_sd_ = max(float(np.std(y_life_tr)), 1e-4)
        sv = y_soh_tr[(m_soh_tr > 0.5) & (alive_tr > 0.5)]
        self.s_mu_ = float(np.mean(sv)) if len(sv) > 0 else 90.0
        self.s_sd_ = max(float(np.std(sv)), 1.0) if len(sv) > 0 else 10.0
        self.models_l_ = []
        self.models_s_ = []

        yl_tr_z = (y_life_tr - self.l_mu_) / self.l_sd_
        yl_va_z = (y_life_va - self.l_mu_) / self.l_sd_
        ys_tr_z = (y_soh_tr - self.s_mu_) / self.s_sd_
        ys_va_z = (y_soh_va - self.s_mu_) / self.s_sd_

        n_jobs = max(1, int(os.environ.get("OMP_NUM_THREADS", hw_guard._N_THREADS)))
        params = dict(
            objective="reg:pseudohubererror",
            huber_slope=1.0,
            base_score=0.0,
            n_estimators=350,
            learning_rate=0.04,
            max_depth=4,
            min_child_weight=8,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.5,
            reg_lambda=2.0,
            random_state=self.seed,
            n_jobs=n_jobs,
            tree_method="hist",
            early_stopping_rounds=25,
        )
        for m in range(self.n_checkpoints):
            tr_ok = alive_tr[:, m] > 0.5
            va_ok = alive_va[:, m] > 0.5
            ml = xgb.XGBRegressor(**params)
            if va_ok.sum() >= 5:
                ml.fit(X_tab_tr[tr_ok, m, :], yl_tr_z[tr_ok], eval_set=[(X_tab_va[va_ok, m, :], yl_va_z[va_ok])], verbose=False)
            else:
                p2 = dict(params)
                p2.pop("early_stopping_rounds", None)
                ml = xgb.XGBRegressor(**p2)
                ml.fit(X_tab_tr[tr_ok, m, :], yl_tr_z[tr_ok], verbose=False)
            self.models_l_.append(ml)

            trs_ok = (alive_tr[:, m] > 0.5) & (m_soh_tr[:, m] > 0.5)
            vas_ok = (alive_va[:, m] > 0.5) & (m_soh_va[:, m] > 0.5)
            if trs_ok.sum() >= 15:
                ms = xgb.XGBRegressor(**params)
                if vas_ok.sum() >= 5:
                    ms.fit(X_tab_tr[trs_ok, m, :], ys_tr_z[trs_ok, m], eval_set=[(X_tab_va[vas_ok, m, :], ys_va_z[vas_ok, m])], verbose=False)
                else:
                    p2 = dict(params)
                    p2.pop("early_stopping_rounds", None)
                    ms = xgb.XGBRegressor(**p2)
                    ms.fit(X_tab_tr[trs_ok, m, :], ys_tr_z[trs_ok, m], verbose=False)
                self.models_s_.append(ms)
            else:
                self.models_s_.append(None)
        return self

    def predict(self, X_tab: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        N, M, _ = X_tab.shape
        mu_l = np.zeros((N, M), dtype=np.float32)
        mu_s = np.full((N, M), self.s_mu_, dtype=np.float32)
        for m in range(M):
            mu_l[:, m] = (self.models_l_[m].predict(X_tab[:, m, :]) * self.l_sd_ + self.l_mu_).astype(np.float32)
            if self.models_s_[m] is not None:
                mu_s[:, m] = (self.models_s_[m].predict(X_tab[:, m, :]) * self.s_sd_ + self.s_mu_).astype(np.float32)
        return mu_l, mu_s


class CausalResMLP(nn.Module):
    """Tabular deep baseline operating independently per checkpoint m on strictly causal X_tab[:, m, :]."""

    def __init__(self, in_dim: int, d_model: int = 128, dropout: float = 0.15) -> None:
        super().__init__()
        self.in_proj = nn.Sequential(nn.LayerNorm(in_dim), nn.Linear(in_dim, d_model), nn.GELU())
        self.block1 = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, d_model), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_model, d_model))
        self.block2 = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, d_model), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_model, d_model))
        self.norm = nn.LayerNorm(d_model)
        self.head_l = nn.Linear(d_model, 1)
        self.head_s = nn.Linear(d_model, 1)

    def forward(self, x_tab: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.in_proj(x_tab)
        h = h + self.block1(h)
        h = h + self.block2(h)
        z = self.norm(h)
        return self.head_l(z).squeeze(-1), self.head_s(z).squeeze(-1), z


class CausalGRUForecaster(nn.Module):
    """Strictly causal unidirectional 2-layer GRU (fp32 safe) reading prefixes 1..t_m."""

    def __init__(
        self,
        in_channels: int = cfg.N_SEQ_CHANNELS,
        d_model: int = 96,
        dropout: float = 0.12,
        checkpoints: Sequence[int] = cfg.CHECKPOINTS,
    ) -> None:
        super().__init__()
        self.checkpoints = tuple(int(c) for c in checkpoints)
        self.stem = nn.Sequential(nn.Linear(in_channels, d_model), nn.LayerNorm(d_model), nn.GELU())
        self.gru = nn.GRU(d_model, d_model, num_layers=2, batch_first=True, dropout=dropout)
        self.norm = nn.LayerNorm(d_model)
        self.head_l = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, 1))
        self.head_s = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, 1))

    def forward(self, x_seq: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.stem(x_seq)
        out, _ = self.gru(h)
        out = self.norm(out)
        zs = [out[:, min(cp, out.shape[1]) - 1, :] for cp in self.checkpoints]
        z = torch.stack(zs, dim=1)
        return self.head_l(z).squeeze(-1), self.head_s(z).squeeze(-1), z


@torch.jit.script
def _slstm_scan(gx: torch.Tensor, w_h: torch.Tensor) -> torch.Tensor:
    B, T, _ = gx.shape
    D = w_h.shape[1]
    h = torch.zeros(B, D, device=gx.device, dtype=gx.dtype)
    c = torch.zeros(B, D, device=gx.device, dtype=gx.dtype)
    n = torch.ones(B, D, device=gx.device, dtype=gx.dtype)
    m = torch.zeros(B, D, device=gx.device, dtype=gx.dtype)
    outs = torch.empty(B, T, D, device=gx.device, dtype=gx.dtype)
    w_ht = w_h.t()
    for t in range(T):
        gates = gx[:, t, :] + torch.mm(h, w_ht)
        i_log, f_log, z_pre, o_pre = gates.chunk(4, dim=-1)
        i_log = torch.clamp(i_log, -8.0, 8.0)
        f_log = torch.clamp(f_log, -8.0, 8.0)
        m_new = torch.maximum(f_log + m, i_log)
        i_t = torch.exp(i_log - m_new)
        f_t = torch.exp(f_log + m - m_new)
        c = f_t * c + i_t * torch.tanh(z_pre)
        n = f_t * n + i_t
        m = m_new
        h = torch.sigmoid(o_pre) * (c / n.clamp_min(1e-4))
        outs[:, t, :] = h
    return outs


class CausalSLSTMCell(nn.Module):
    """Stabilized Exponential-Gated sLSTM block (Beck et al., NeurIPS 2024 xLSTM)."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.d_model = d_model
        self.proj_x = nn.Linear(d_model, 4 * d_model)
        self.proj_h = nn.Linear(d_model, 4 * d_model, bias=False)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gx = self.proj_x(x)
        outs = _slstm_scan(gx, self.proj_h.weight)
        return self.norm(outs + x)


class CausalXLSTMForecaster(nn.Module):
    """Strictly causal sLSTM/xLSTM sequence baseline (NeurIPS 2024)."""

    def __init__(
        self,
        in_channels: int = cfg.N_SEQ_CHANNELS,
        d_model: int = 96,
        dropout: float = 0.12,
        checkpoints: Sequence[int] = cfg.CHECKPOINTS,
    ) -> None:
        super().__init__()
        self.checkpoints = tuple(int(c) for c in checkpoints)
        self.stem = nn.Sequential(nn.Linear(in_channels, d_model), nn.LayerNorm(d_model), nn.GELU())
        self.slstm1 = CausalSLSTMCell(d_model)
        self.ffn = nn.Sequential(nn.Linear(d_model, d_model * 2), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_model * 2, d_model))
        self.slstm2 = CausalSLSTMCell(d_model)
        self.norm = nn.LayerNorm(d_model)
        self.head_l = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, 1))
        self.head_s = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, 1))

    def forward(self, x_seq: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.stem(x_seq)
        h = self.slstm1(h)
        h = h + self.ffn(h)
        h = self.norm(self.slstm2(h))
        zs = [h[:, min(cp, h.shape[1]) - 1, :] for cp in self.checkpoints]
        z = torch.stack(zs, dim=1)
        return self.head_l(z).squeeze(-1), self.head_s(z).squeeze(-1), z


def train_generic_neural_forecaster(
    model: nn.Module,
    X_tr: np.ndarray,
    y_life_tr: np.ndarray,
    y_soh_tr: np.ndarray,
    m_soh_tr: np.ndarray,
    alive_tr: np.ndarray,
    X_va: np.ndarray,
    y_life_va: np.ndarray,
    y_soh_va: np.ndarray,
    m_soh_va: np.ndarray,
    alive_va: np.ndarray,
    seed: int = 42,
    epochs: int = 75,
    batch_size: int = 64,
    lr: float = 1.5e-3,
    device: str | None = None,
) -> Tuple[nn.Module, Dict[str, float]]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

    l_mu = float(np.mean(y_life_tr))
    l_sd = max(float(np.std(y_life_tr)), 1e-4)
    sv = y_soh_tr[(m_soh_tr > 0.5) & (alive_tr > 0.5)]
    s_mu = float(np.mean(sv)) if len(sv) > 0 else 90.0
    s_sd = max(float(np.std(sv)), 1.0) if len(sv) > 0 else 10.0

    model = model.to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)

    x_tr_t = torch.from_numpy(X_tr).float().to(dev)
    yl_tr_t = torch.from_numpy((y_life_tr - l_mu) / l_sd).float().to(dev)
    ys_tr_t = torch.from_numpy((y_soh_tr - s_mu) / s_sd).float().to(dev)
    ms_tr_t = torch.from_numpy(m_soh_tr.astype(np.float32)).to(dev)
    al_tr_t = torch.from_numpy(alive_tr.astype(np.float32)).to(dev)

    x_va_t = torch.from_numpy(X_va).float().to(dev)
    yl_va_t = torch.from_numpy((y_life_va - l_mu) / l_sd).float().to(dev)
    ys_va_t = torch.from_numpy((y_soh_va - s_mu) / s_sd).float().to(dev)
    ms_va_t = torch.from_numpy(m_soh_va.astype(np.float32)).to(dev)
    al_va_t = torch.from_numpy(alive_va.astype(np.float32)).to(dev)

    best_val = math.inf
    best_state = None
    wait = 0
    n_tr = len(X_tr)
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(n_tr, device=dev)
        for st in range(0, n_tr, batch_size):
            idx = perm[st : st + batch_size]
            opt.zero_grad(set_to_none=True)
            mu_l, mu_s, _ = model(x_tr_t[idx])
            al = al_tr_t[idx]
            ms = ms_tr_t[idx] * al
            ll = (F.huber_loss(mu_l, yl_tr_t[idx].unsqueeze(1).expand_as(mu_l), reduction="none", delta=1.0) * al).sum() / al.sum().clamp_min(1.0)
            ls = (F.huber_loss(mu_s, ys_tr_t[idx], reduction="none", delta=1.0) * ms).sum() / ms.sum().clamp_min(1.0)
            loss = ll + 0.5 * ls
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            vl, vs, _ = model(x_va_t)
            val_l = (F.huber_loss(vl, yl_va_t.unsqueeze(1).expand_as(vl), reduction="none", delta=1.0) * al_va_t).sum() / al_va_t.sum().clamp_min(1.0)
            ms_v = ms_va_t * al_va_t
            val_s = (F.huber_loss(vs, ys_va_t, reduction="none", delta=1.0) * ms_v).sum() / ms_v.sum().clamp_min(1.0)
            vt = float((val_l + 0.5 * val_s).item())
        if vt < best_val - 1e-5:
            best_val = vt
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= 18:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model, {"l_mu": l_mu, "l_sd": l_sd, "s_mu": s_mu, "s_sd": s_sd, "best_val_loss": best_val}


@torch.no_grad()
def predict_generic_neural(
    model: nn.Module,
    stats: Dict[str, float],
    X: np.ndarray,
    device: str | None = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = model.to(dev).eval()
    mu_l_n, mu_s_n, z = model(torch.from_numpy(X).float().to(dev))
    mu_l = (mu_l_n.cpu().numpy() * stats["l_sd"]) + stats["l_mu"]
    mu_s = (mu_s_n.cpu().numpy() * stats["s_sd"]) + stats["s_mu"]
    return mu_l.astype(np.float32), mu_s.astype(np.float32), z.cpu().numpy().astype(np.float32)
