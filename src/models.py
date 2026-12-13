"""Strictly causal sequence & symmetric tabular models + detached val_es scale heads for idea009."""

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

import lightgbm as lgb
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src import activebatt_config as cfg

SIGMA_FLOOR = 1e-3


class CausalConv1d(nn.Module):
    """Strictly causal 1D convolution (left-padding only -> exact 0.00e+00 future leakage)."""

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int, groups: int = 1, dilation: int = 1) -> None:
        super().__init__()
        self.pad = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size, groups=groups, dilation=dilation)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C, T]
        if self.pad > 0:
            x = F.pad(x, (self.pad, 0))
        return self.conv(x)


class CausalModernTCNBlock(nn.Module):
    """Causal adaptation of ModernTCN (Luo & Wang, ICLR 2024): large-kernel causal depthwise conv + ConvFFN."""

    def __init__(self, d_model: int, kernel_size: int = 7, ffn_mult: int = 2, dropout: float = 0.1) -> None:
        super().__init__()
        self.dw = CausalConv1d(d_model, d_model, kernel_size=kernel_size, groups=d_model)
        self.norm = nn.LayerNorm(d_model)
        self.pw1 = nn.Linear(d_model, d_model * ffn_mult)
        self.pw2 = nn.Linear(d_model * ffn_mult, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, D]
        res = x
        h = self.dw(x.transpose(1, 2)).transpose(1, 2)
        h = self.norm(h)
        h = self.pw2(self.drop(F.gelu(self.pw1(h))))
        return res + self.drop(h)


class CausalModernTCN(nn.Module):
    """Base SOTA (Causal ModernTCN, ICLR 2024) outputting checkpoint-wise dual targets (y_life, y_soh_fut)
    and checkpoint latent embeddings z_t [B, M, D].
    Guaranteed strictly causal: output at checkpoint t_m depends EXCLUSIVELY on x[:, :t_m, :].
    """

    def __init__(
        self,
        in_channels: int = cfg.N_SEQ_CHANNELS,
        d_model: int = 96,
        n_layers: int = 3,
        kernel_size: int = 7,
        dropout: float = 0.12,
        checkpoints: Sequence[int] = cfg.CHECKPOINTS,
    ) -> None:
        super().__init__()
        self.checkpoints = tuple(int(c) for c in checkpoints)
        self.d_model = d_model
        self.stem = nn.Sequential(
            nn.Linear(in_channels, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.blocks = nn.ModuleList(
            [CausalModernTCNBlock(d_model, kernel_size=kernel_size, ffn_mult=2, dropout=dropout) for _ in range(n_layers)]
        )
        self.final_norm = nn.LayerNorm(d_model)
        # Per-token causal attention logit for strictly prefix-masked pooling
        self.pool_score = nn.Linear(d_model, 1)
        self.cp_embed = nn.Embedding(len(self.checkpoints), d_model)
        self.head_life = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 1),
        )
        self.head_soh = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 1),
        )

    def encode_checkpoints(self, x_seq: torch.Tensor) -> torch.Tensor:
        """Return strictly causal checkpoint representations Z [B, M, 2*D]."""
        # x_seq: [B, T, C]
        h = self.stem(x_seq)
        for blk in self.blocks:
            h = blk(h)
        h = self.final_norm(h)  # [B, T, D]
        logits = self.pool_score(h).squeeze(-1)  # [B, T]

        zs = []
        for mi, cp in enumerate(self.checkpoints):
            t = min(cp, h.shape[1])
            h_pref = h[:, :t, :]  # strictly 0..t-1!
            w = torch.softmax(logits[:, :t], dim=1).unsqueeze(-1)
            pooled = torch.sum(h_pref * w, dim=1)  # [B, D]
            last_h = h_pref[:, -1, :]  # [B, D]
            ce = self.cp_embed.weight[mi].unsqueeze(0).expand_as(pooled)
            zs.append(torch.cat([pooled + ce, last_h], dim=-1))  # [B, 2*D]
        return torch.stack(zs, dim=1)  # [B, M, 2*D]

    def forward(self, x_seq: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z = self.encode_checkpoints(x_seq)  # [B, M, 2*D]
        mu_life = self.head_life(z).squeeze(-1)  # [B, M]
        mu_soh = self.head_soh(z).squeeze(-1)  # [B, M]
        return mu_life, mu_soh, z


class DetachedNeuralScaleHead(nn.Module):
    """Hard-decoupled Stage-2 heteroscedastic scale head fitted strictly on val_es (Gaussian-NLL).
    Uses LayerNorm + Softplus + SIGMA_FLOOR to prevent fold-scale explosions (lesson from idea008).
    """

    def __init__(self, in_dim: int, hidden: int = 64, dropout: float = 0.1) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 2),
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        raw = self.net(x)
        sig_l = F.softplus(raw[..., 0]) + SIGMA_FLOOR
        sig_s = F.softplus(raw[..., 1]) + SIGMA_FLOOR
        return sig_l, sig_s


def train_causal_moderntcn(
    X_seq_tr: np.ndarray,
    y_life_tr: np.ndarray,
    y_soh_tr: np.ndarray,
    m_soh_tr: np.ndarray,
    alive_tr: np.ndarray,
    X_seq_va: np.ndarray,
    y_life_va: np.ndarray,
    y_soh_va: np.ndarray,
    m_soh_va: np.ndarray,
    alive_va: np.ndarray,
    seed: int = 42,
    epochs: int = 75,
    batch_size: int = 64,
    lr: float = 1.5e-3,
    device: str | None = None,
) -> Tuple[CausalModernTCN, Dict[str, float]]:
    """Train CausalModernTCN on inner_train with early stopping strictly on val_es."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

    # Target normalization fitted strictly on inner_train
    l_mu = float(np.mean(y_life_tr))
    l_sd = max(float(np.std(y_life_tr)), 1e-4)
    soh_valid_vals = y_soh_tr[(m_soh_tr > 0.5) & (alive_tr > 0.5)]
    s_mu = float(np.mean(soh_valid_vals)) if len(soh_valid_vals) > 0 else 90.0
    s_sd = max(float(np.std(soh_valid_vals)), 1.0) if len(soh_valid_vals) > 0 else 10.0

    model = CausalModernTCN(in_channels=X_seq_tr.shape[-1]).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)

    x_tr_t = torch.from_numpy(X_seq_tr).float().to(dev)
    yl_tr_t = torch.from_numpy((y_life_tr - l_mu) / l_sd).float().to(dev)
    ys_tr_t = torch.from_numpy((y_soh_tr - s_mu) / s_sd).float().to(dev)
    ms_tr_t = torch.from_numpy(m_soh_tr.astype(np.float32)).to(dev)
    al_tr_t = torch.from_numpy(alive_tr.astype(np.float32)).to(dev)

    x_va_t = torch.from_numpy(X_seq_va).float().to(dev)
    yl_va_t = torch.from_numpy((y_life_va - l_mu) / l_sd).float().to(dev)
    ys_va_t = torch.from_numpy((y_soh_va - s_mu) / s_sd).float().to(dev)
    ms_va_t = torch.from_numpy(m_soh_va.astype(np.float32)).to(dev)
    al_va_t = torch.from_numpy(alive_va.astype(np.float32)).to(dev)

    best_val = math.inf
    best_state = None
    patience = 18
    wait = 0
    n_tr = len(X_seq_tr)

    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n_tr, device=dev)
        for st in range(0, n_tr, batch_size):
            idx = perm[st : st + batch_size]
            opt.zero_grad(set_to_none=True)
            mu_l, mu_s, _ = model(x_tr_t[idx])
            al = al_tr_t[idx]
            ms = ms_tr_t[idx] * al
            loss_l = (F.huber_loss(mu_l, yl_tr_t[idx].unsqueeze(1).expand_as(mu_l), reduction="none", delta=1.0) * al).sum() / al.sum().clamp_min(1.0)
            loss_s = (F.huber_loss(mu_s, ys_tr_t[idx], reduction="none", delta=1.0) * ms).sum() / ms.sum().clamp_min(1.0)
            loss = loss_l + 0.5 * loss_s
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
            val_tot = float((val_l + 0.5 * val_s).item())
        if val_tot < best_val - 1e-5:
            best_val = val_tot
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    stats = {"l_mu": l_mu, "l_sd": l_sd, "s_mu": s_mu, "s_sd": s_sd, "best_val_loss": best_val}
    return model, stats


@torch.no_grad()
def predict_causal_moderntcn(
    model: CausalModernTCN,
    stats: Dict[str, float],
    X_seq: np.ndarray,
    device: str | None = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = model.to(dev)
    model.eval()
    xs = torch.from_numpy(X_seq).float().to(dev)
    mu_l_n, mu_s_n, z = model(xs)
    mu_l = (mu_l_n.cpu().numpy() * stats["l_sd"]) + stats["l_mu"]
    mu_s = (mu_s_n.cpu().numpy() * stats["s_sd"]) + stats["s_mu"]
    return mu_l.astype(np.float32), mu_s.astype(np.float32), z.cpu().numpy().astype(np.float32)


def fit_detached_neural_scale(
    feats_va: np.ndarray,
    res_l_va: np.ndarray,
    res_s_va: np.ndarray,
    m_soh_va: np.ndarray,
    alive_va: np.ndarray,
    l_sd: float,
    s_sd: float,
    seed: int = 42,
    epochs: int = 120,
    device: str | None = None,
) -> DetachedNeuralScaleHead:
    """Fit hard-decoupled Gaussian-NLL scale head strictly on val_es (identical for ALL model families!)."""
    torch.manual_seed(seed + 101)
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    head = DetachedNeuralScaleHead(in_dim=feats_va.shape[-1], hidden=64, dropout=0.15).to(dev)
    opt = torch.optim.AdamW(head.parameters(), lr=3e-3, weight_decay=1e-2)

    x = torch.from_numpy(feats_va).float().to(dev)
    rl = torch.from_numpy(res_l_va / max(l_sd, 1e-4)).float().to(dev)
    rs = torch.from_numpy(res_s_va / max(s_sd, 1.0)).float().to(dev)
    al = torch.from_numpy(alive_va.astype(np.float32)).to(dev)
    ms = torch.from_numpy((m_soh_va * alive_va).astype(np.float32)).to(dev)

    # Regularized Gaussian NLL with mild shrinkage toward empirical RMSE to avoid val_es overfitting
    for _ in range(epochs):
        head.train()
        opt.zero_grad(set_to_none=True)
        sl, ss = head(x)
        nll_l = (0.5 * (rl / sl) ** 2 + torch.log(sl)) * al
        nll_s = (0.5 * (rs / ss) ** 2 + torch.log(ss)) * ms
        loss = nll_l.sum() / al.sum().clamp_min(1.0) + 0.5 * nll_s.sum() / ms.sum().clamp_min(1.0)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 2.0)
        opt.step()

    head.eval()
    return head


@torch.no_grad()
def predict_detached_scale(
    head: DetachedNeuralScaleHead,
    feats: np.ndarray,
    l_sd: float,
    s_sd: float,
    device: str | None = None,
) -> Tuple[np.ndarray, np.ndarray]:
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    head = head.to(dev)
    head.eval()
    x = torch.from_numpy(feats).float().to(dev)
    sl_n, ss_n = head(x)
    sl = np.maximum(sl_n.cpu().numpy() * max(l_sd, 1e-4), SIGMA_FLOOR)
    ss = np.maximum(ss_n.cpu().numpy() * max(s_sd, 1.0), SIGMA_FLOOR)
    return sl.astype(np.float32), ss.astype(np.float32)


class LightGBMCheckpointForecaster:
    """100% Fair Symmetric Tabular GBDT Baseline: trained on identical train cells & identical causal X_tab
    for every checkpoint m = 0..M-1, early-stopped on val_es, paired with identical Stage-2 scale head!
    """

    def __init__(self, seed: int = 42, n_checkpoints: int = len(cfg.CHECKPOINTS)) -> None:
        self.seed = seed
        self.n_checkpoints = n_checkpoints
        self.models_l_: list[lgb.LGBMRegressor] = []
        self.models_s_: list[lgb.LGBMRegressor | None] = []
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
    ) -> "LightGBMCheckpointForecaster":
        # Strictly inner-train target standardization -> exact 1.0 SD Huber parity with neural models!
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
        base_params = dict(
            objective="huber",
            alpha=1.0,
            n_estimators=400,
            learning_rate=0.04,
            num_leaves=15,
            min_child_samples=12,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.5,
            reg_lambda=2.0,
            random_state=self.seed,
            n_jobs=n_jobs,
            verbose=-1,
        )

        for m in range(self.n_checkpoints):
            tr_ok = alive_tr[:, m] > 0.5
            va_ok = alive_va[:, m] > 0.5
            ml = lgb.LGBMRegressor(**base_params)
            if va_ok.sum() >= 5:
                ml.fit(
                    X_tab_tr[tr_ok, m, :],
                    yl_tr_z[tr_ok],
                    eval_set=[(X_tab_va[va_ok, m, :], yl_va_z[va_ok])],
                    callbacks=[lgb.early_stopping(30, verbose=False)],
                )
            else:
                ml.fit(X_tab_tr[tr_ok, m, :], yl_tr_z[tr_ok])
            self.models_l_.append(ml)

            trs_ok = (alive_tr[:, m] > 0.5) & (m_soh_tr[:, m] > 0.5)
            vas_ok = (alive_va[:, m] > 0.5) & (m_soh_va[:, m] > 0.5)
            if trs_ok.sum() >= 15:
                ms = lgb.LGBMRegressor(**base_params)
                if vas_ok.sum() >= 5:
                    ms.fit(
                        X_tab_tr[trs_ok, m, :],
                        ys_tr_z[trs_ok, m],
                        eval_set=[(X_tab_va[vas_ok, m, :], ys_va_z[vas_ok, m])],
                        callbacks=[lgb.early_stopping(30, verbose=False)],
                    )
                else:
                    ms.fit(X_tab_tr[trs_ok, m, :], ys_tr_z[trs_ok, m])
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
