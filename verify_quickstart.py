#!/usr/bin/env python3
"""Fast (<10 s) synthetic quickstart verifier for ActiveBatt-Agent.

Verifies without requiring external raw battery archives:
  1. Exact PyTorch parameter counts matching the manuscript:
     CausalModernTCN (154,371), CausalGRUForecaster (132,482),
     CausalXLSTMForecaster (206,498), CausalResMLP (73,832),
     DetachedNeuralScaleHead (3,560 single / 3,626 Dual-Engine).
  2. Strict causal filtration (0.00e+00 future perturbation drift) for
     extract_causal_checkpoint_features and CausalModernTCN.
  3. FittedQ and SimplexVoI sequential stopping execution + exact
     degeneration at w = (1, 0, 0, 0, 0) matching Heuristic-Width.
  4. Theorem 2 AnytimeValidSeqCP calibration and covariate-shift RBF-WCP
     explicit N_eff < 9 abstention.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from src import activebatt_config as cfg  # noqa: E402
from src.agent import (  # noqa: E402
    FittedQStopPolicy,
    SimplexVoIStopPolicy,
    build_agent_state_matrix,
    fit_train_fingerprint_stats,
    heuristic_width_stop,
)
from src.baselines_full import CausalGRUForecaster, CausalResMLP, CausalXLSTMForecaster  # noqa: E402
from src.conformal import AnytimeValidSeqCP  # noqa: E402
from src.features import extract_causal_checkpoint_features  # noqa: E402
from src.models import CausalModernTCN, DetachedNeuralScaleHead  # noqa: E402


def _nparams(m: torch.nn.Module) -> int:
    return int(sum(p.numel() for p in m.parameters()))


def main() -> None:
    t0 = time.perf_counter()
    torch.manual_seed(2026)
    rng = np.random.default_rng(2026)

    # 1. Exact parameter count verification
    tcn = CausalModernTCN(cfg.N_SEQ_CHANNELS).eval()
    gru = CausalGRUForecaster(cfg.N_SEQ_CHANNELS).eval()
    xlstm = CausalXLSTMForecaster(cfg.N_SEQ_CHANNELS).eval()
    resmlp = CausalResMLP(51).eval()
    sc_single = DetachedNeuralScaleHead(51).eval()
    sc_ens = DetachedNeuralScaleHead(52).eval()

    expected = {
        "CausalModernTCN": (tcn, 154371),
        "CausalGRUForecaster": (gru, 132482),
        "CausalXLSTMForecaster": (xlstm, 206498),
        "CausalResMLP": (resmlp, 73832),
        "DetachedNeuralScaleHead(51)": (sc_single, 3560),
        "DetachedNeuralScaleHead(52)": (sc_ens, 3626),
    }
    for name, (mod, exp_n) in expected.items():
        got = _nparams(mod)
        assert got == exp_n, f"Parameter mismatch for {name}: got {got}, expected {exp_n}"
    print("[PASS] 1/4 Exact PyTorch parameter counts verified.")

    # 2. Strict causal filtration check (perturbing cycles > 30 cannot affect cp <= 30)
    n_cells = 40
    x_seq = rng.normal(0.0, 0.2, size=(n_cells, cfg.T_MAX, cfg.N_SEQ_CHANNELS)).astype(np.float32)
    x_seq[:, :, 0] = np.clip(1.0 - np.linspace(0.0, 0.15, cfg.T_MAX)[None, :], 0.2, 2.0)
    cyc_valid = np.ones((n_cells, cfg.T_MAX), dtype=np.float32)
    mt_seq = np.ones((n_cells, cfg.T_MAX), dtype=np.float32)

    x_tab_a = extract_causal_checkpoint_features(x_seq, cyc_valid, mt_seq)
    x_seq_pert = x_seq.copy()
    x_seq_pert[:, 30:, :] += 7.5
    x_tab_b = extract_causal_checkpoint_features(x_seq_pert, cyc_valid, mt_seq)
    feat_drift = float(np.max(np.abs(x_tab_a[:, :3, :] - x_tab_b[:, :3, :])))
    assert feat_drift == 0.0, f"Causal tabular feature drift detected: {feat_drift}"

    with torch.no_grad():
        la, sa, _ = tcn(torch.from_numpy(x_seq[:8]))
        lb, sb, _ = tcn(torch.from_numpy(x_seq_pert[:8]))
    tcn_drift = float(max((la[:, :3] - lb[:, :3]).abs().max().item(), (sa[:, :3] - sb[:, :3]).abs().max().item()))
    assert tcn_drift == 0.0, f"CausalModernTCN future filtration drift detected: {tcn_drift}"
    print(f"[PASS] 2/4 Strict causal filtration verified (tab drift={feat_drift:.2e}, TCN drift={tcn_drift:.2e}).")

    # 3. Active stopping controllers (FittedQ + SimplexVoI + Heuristic degeneration)
    m_cp = len(cfg.CHECKPOINTS)
    alive = np.ones((n_cells, m_cp), dtype=np.float32)
    m_soh = np.ones((n_cells, m_cp), dtype=np.float32)
    eol = rng.integers(150, 900, size=n_cells).astype(np.int32)
    y_l = np.log1p(eol).astype(np.float32)
    y_s = rng.uniform(75.0, 98.0, size=(n_cells, m_cp)).astype(np.float32)
    mu_l = y_l[:, None] + rng.normal(0.0, 0.20, size=(n_cells, m_cp)).astype(np.float32)
    mu_s = y_s + rng.normal(0.0, 1.5, size=(n_cells, m_cp)).astype(np.float32)
    sig_l = rng.uniform(0.15, 0.45, size=(n_cells, m_cp)).astype(np.float32)
    sig_s = rng.uniform(1.0, 3.0, size=(n_cells, m_cp)).astype(np.float32)
    dis = np.abs(rng.normal(0.0, 0.12, size=(n_cells, m_cp))).astype(np.float32)
    l_sd = float(np.std(y_l))
    s_sd = float(np.std(y_s))

    fp_mu, fp_sd = fit_train_fingerprint_stats(x_tab_a[:24])
    st = build_agent_state_matrix(x_tab_a, mu_l, sig_l, mu_s, sig_s, l_sd, s_sd, fp_mu, fp_sd, epistemic_disagree=dis)

    fq = FittedQStopPolicy(lambda_cost=0.38, lambda_width=0.25, ridge_alpha=40.0, enable_escalate=False)
    fq.fit(st[:24], y_l[:24], eol[:24], mu_l[:24], sig_l[:24], y_s[:24], mu_s[:24], sig_s[:24], m_soh[:24], alive[:24], l_sd, s_sd)
    fq_idx, fq_cyc, _, _ = fq.decide(st[24:], alive[24:], eol[24:])
    assert fq_idx.shape == (16,) and fq_cyc.shape == (16,)

    voi = SimplexVoIStopPolicy()
    voi.fit(st[:24], y_l[:24], eol[:24], mu_l[:24], alive[:24], seed=42)
    voi.weights_ = np.array([1.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    voi_idx, _, _ = voi.decide_at_threshold(st[24:], 0.38, alive[24:], eol[24:])
    heur_idx, _, _ = heuristic_width_stop(sig_l[24:], l_sd, 0.38, alive[24:], eol[24:])
    assert np.array_equal(voi_idx, heur_idx), "Degeneration mismatch vs Heuristic-Width!"
    print("[PASS] 3/4 FittedQ, SimplexVoI, and exact 0.00e+00 Heuristic-Width degeneration verified.")

    # 4. Theorem 2 AnytimeValidSeqCP & RBF-WCP abstention check
    labs = np.array(["LAB_A" if i < 20 else "LAB_B" for i in range(n_cells)])
    cp = AnytimeValidSeqCP(alpha=0.10)
    cp.fit(
        y_l[:24], mu_l[:24], sig_l[:24],
        y_s[:24], mu_s[:24], sig_s[:24],
        m_soh[:24], alive[:24], labs=labs[:24],
        fingerprints=x_tab_a[:24, 0, [5, 8, 18, 20, 27, 39]],
    )
    assert np.isfinite(cp.q_global_) and np.isfinite(cp.q_life_)
    qj_far, ql_far, n_eff_far = cp.wcp_threshold(np.full(6, 1e4, dtype=np.float64), bandwidth=2.5)
    assert np.isinf(qj_far) and np.isinf(ql_far) and n_eff_far < 9.0, "Expected +inf abstention for extreme OOD point!"
    print(f"[PASS] 4/4 Theorem 2 AnytimeValidSeqCP (q_joint={cp.q_global_:.3f}, q_life={cp.q_life_:.3f}) & RBF-WCP abstention verified.")

    elapsed = time.perf_counter() - t0
    print(f"\nALL QUICKSTART CHECKS PASSED in {elapsed:.2f}s!")


if __name__ == "__main__":
    main()
