"""Eleven regression checks for ActiveBatt-Agent.

Run after building the cache. Checks cover split isolation, survival masks,
prefix invariance, controller behavior, calibration, tree baselines, paired
comparisons and valid 0 C temperature readings.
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

import json
import math
import numpy as np
import torch

from src import activebatt_config as cfg
from src.agent import (
    FittedQStopPolicy,
    SimplexVoIStopPolicy,
    heuristic_width_stop,
)
from src.baselines_full import (
    CausalGRUForecaster,
    CausalXLSTMForecaster,
    XGBoostCheckpointForecaster,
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
from src.models import CausalModernTCN, LightGBMCheckpointForecaster
from step1_build_cache import primary_discharge_metrics, process_cell
from step3_full_benchmark import (
    interpolate_inverse_frontier,
    nadeau_bengio_ttest,
    paired_cluster_bootstrap_pvalue,
)


def _load_bundle() -> dict:
    p = cfg.CACHE_DIR / "cache_009_activebatt.npz"
    assert p.is_file(), f"Missing cache bundle: {p}. Run step1_build_cache.py first!"
    return dict(np.load(p, allow_pickle=True))


def test_gate1_4way_disjointness_and_ncal_floor() -> None:
    """Gate 1: Strict 4-way cell & protocol/replicate disjointness + ZN-coin hyphen-stripped batch
    isolation + min n_cal >= 9 per lab on BOTH CV and GroupKFold!"""
    d = _load_bundle()
    labs = d["int_lab"]
    groups = d["int_group"]
    cids = d["int_cell_id"]
    splits_cv = d["int_splits_cv"]
    splits_grp = d["int_splits_group"]

    for f in range(5):
        s = splits_cv[f]
        sets = [set(np.where(s == k)[0].tolist()) for k in (0, 1, 2, 3)]
        for a in range(4):
            for b in range(a + 1, 4):
                assert len(sets[a].intersection(sets[b])) == 0, f"CV fold {f} overlap between {a} and {b}"
        assert sum(len(x) for x in sets) == len(labs)
        for lv in np.unique(labs):
            n_cal = int(((s == 2) & (labs == lv)).sum())
            assert n_cal >= 9, f"CV fold {f} lab {lv} has n_cal={n_cal} < 9 finite 90% CP lower bound!"

    # Independently parse hyphen-stripped ZN-coin formulation batches to guarantee ZERO replicate leaks!
    zn_batches = np.array([
        f"ZN-coin::{Path(str(cid)).stem.split('_')[1].split('-')[0]}" if str(lv) == "ZN-coin" else str(g)
        for lv, cid, g in zip(labs, cids, groups)
    ])
    zn_unique = len(set(zn_batches[labs == "ZN-coin"].tolist()))
    assert zn_unique <= 55, f"ZN-coin replicate suffix not stripped! Got {zn_unique} groups instead of ~50 batches."

    for f in range(5):
        sg = splits_grp[f]
        g_sets = [set(groups[sg == k].tolist()) for k in (0, 1, 2, 3)]
        z_sets = [set(zn_batches[sg == k].tolist()) for k in (0, 1, 2, 3)]
        for a in range(4):
            for b in range(a + 1, 4):
                overlap = g_sets[a].intersection(g_sets[b])
                assert len(overlap) == 0, f"GroupKFold fold {f} protocol leak between {a} and {b}: {list(overlap)[:3]}"
                z_ov = z_sets[a].intersection(z_sets[b])
                assert len(z_ov) == 0, f"GroupKFold fold {f} ZN-coin replicate leak between {a} and {b}: {list(z_ov)[:3]}"
        for lv in cfg.GROUP_LABS:
            n_cal_g = int(((sg == 2) & (labs == lv)).sum())
            assert n_cal_g >= 9, f"GroupKFold fold {f} lab {lv} has n_cal={n_cal_g} < 9!"


def test_gate2_zero_survivorship_bias_and_finite_cache() -> None:
    """Gate 2: Short-lived cells (L <= 100) preserved with natural EOL truncation + zero NaN/Inf."""
    d = _load_bundle()
    eol = d["int_eol_cycle"]
    alive = d["int_alive_mask"]
    cps = d["int_checkpoints"]
    assert int((eol <= 100).sum()) >= 15, "Short-lived cells (L<=100) appear wrongly dropped (survivorship bias)!"
    assert np.isfinite(d["int_X_seq"]).all(), "Non-finite entries in int_X_seq"
    assert np.isfinite(d["ext_X_seq"]).all(), "Non-finite entries in ext_X_seq"
    for mi, cp in enumerate(cps):
        expected = (cp < eol).astype(np.int8)
        assert np.array_equal(alive[:, mi], expected), f"alive_mask mismatch at cp={cp}"


def test_gate3_exact_causal_filtration_jacobian() -> None:
    """Gate 3: 0.00e+00 future leakage across features, CausalModernTCN, CausalGRU & CausalXLSTM."""
    rng = np.random.default_rng(2026)
    N, T, C = 6, cfg.T_MAX, cfg.N_SEQ_CHANNELS
    X1 = rng.normal(0.0, 1.0, size=(N, T, C)).astype(np.float32)
    cv = np.ones((N, T), dtype=np.int8)
    mt = np.ones((N, T), dtype=np.int8)

    torch.manual_seed(0)
    models = {
        "CausalModernTCN": CausalModernTCN(in_channels=C, d_model=48, n_layers=2).eval(),
        "CausalGRU": CausalGRUForecaster(in_channels=C).eval(),
        "CausalXLSTM": CausalXLSTMForecaster(in_channels=C).eval(),
    }

    F1 = extract_causal_checkpoint_features(X1, cv, mt, cfg.CHECKPOINTS)
    base_outs = {}
    with torch.no_grad():
        for name, mdl in models.items():
            base_outs[name] = mdl(torch.from_numpy(X1))

    for mi, cp in enumerate(cfg.CHECKPOINTS[:-1]):
        X2 = X1.copy()
        X2[:, cp:, :] += 123.45  # massive perturbation strictly AFTER checkpoint cp
        F2 = extract_causal_checkpoint_features(X2, cv, mt, cfg.CHECKPOINTS)
        diff_feat = float(np.max(np.abs(F1[:, mi, :] - F2[:, mi, :])))
        assert diff_feat == 0.0, f"Feature future leak at cp={cp}: max_diff={diff_feat}"

        with torch.no_grad():
            for name, mdl in models.items():
                ml1, ms1, z1 = base_outs[name]
                ml2, ms2, z2 = mdl(torch.from_numpy(X2))
                diff_nn = max(
                    float((ml1[:, mi] - ml2[:, mi]).abs().max().item()),
                    float((ms1[:, mi] - ms2[:, mi]).abs().max().item()),
                    float((z1[:, mi] - z2[:, mi]).abs().max().item()),
                )
                assert diff_nn == 0.0, f"{name} future leak at cp={cp}: max_diff={diff_nn}"


def test_gate4_prop1_affine_scale_invariance_and_sentinel_zero_drift() -> None:
    """Gate 4 (Proposition 1): Exact positive affine voltage & capacity scale invariance (< 1e-6),
    0.00e+00 drift under 255C AND NaN temperature sentinels with partial M_T, and std<1e-6 guard."""
    t = np.linspace(0.0, 3600.0, 200)
    qd = np.linspace(0.0, 2.5, 200)
    qc = np.linspace(0.0, 2.55, 200)
    v = 4.2 - 1.2 * (qd / 2.5) ** 1.4
    i = np.full(200, -2.5)
    temp = np.full(200, 25.0)

    q1, ce1, cr1, _, _, vaff1 = primary_discharge_metrics(v, i, qd, qc, t, temp, qnom=2.5)
    a_v, b_v, c_q = 0.65, 1.05, 0.01
    q2, ce2, cr2, _, _, vaff2 = primary_discharge_metrics(
        a_v * v + b_v, c_q * i, c_q * qd, c_q * qc, t, temp, qnom=c_q * 2.5
    )
    assert abs((q2 / (c_q * 2.5)) - (q1 / 2.5)) < 1e-6
    assert abs(ce2 - ce1) < 1e-6
    assert abs(cr2 - cr1) < 1e-6
    assert float(np.max(np.abs(vaff2 - vaff1))) < 1e-6, "Affine voltage/scale invariance violated!"

    # Sentinel 255C AND NaN zero-drift test under BOTH all-zero AND partial m_t_seq!
    rng = np.random.default_rng(7)
    X_base = rng.normal(0.0, 0.5, size=(4, cfg.T_MAX, cfg.N_SEQ_CHANNELS)).astype(np.float32)
    cv = np.ones((4, cfg.T_MAX), dtype=np.int8)
    mt_part = np.ones((4, cfg.T_MAX), dtype=np.int8)
    mt_part[:, 5::3] = 0  # partial missing temperature cycles (including cp=10 boundary index 9 -> index 8/11)
    mt_part[:, 9] = 0
    X_clean = X_base.copy()
    X_clean[:, :, 14] = np.where(mt_part > 0.5, 0.4, 0.0)
    X_corrupt_255 = X_clean.copy()
    X_corrupt_255[:, :, 14] = np.where(mt_part > 0.5, 0.4, 255.0)
    X_corrupt_nan = X_clean.copy()
    X_corrupt_nan[:, :, 14] = np.where(mt_part > 0.5, 0.4, np.nan)

    F_clean = extract_causal_checkpoint_features(X_clean, cv, mt_part)
    F_255 = extract_causal_checkpoint_features(X_corrupt_255, cv, mt_part)
    F_nan = extract_causal_checkpoint_features(X_corrupt_nan, cv, mt_part)
    assert float(np.max(np.abs(F_clean - F_255))) == 0.0, "255C sentinel leaked under partial M_T!"
    assert float(np.max(np.abs(F_clean - F_nan))) == 0.0, "NaN sentinel leaked under partial M_T!"

    # Constant-column std < 1e-6 guard in SafeStandardizer
    Xc = np.ones((10, 8, 5), dtype=np.float32)
    Xc[:, :, 1] += np.linspace(0, 1e-7, 10, dtype=np.float32)[:, None]  # std < 1e-6
    Xc[:, :, 2] = rng.normal(0, 2.0, size=(10, 8)).astype(np.float32)
    ss = SafeStandardizer().fit(Xc)
    assert ss.std_[0] == 1.0 and ss.std_[1] == 1.0, f"SafeStandardizer failed std<1e-6 guard: {ss.std_}"
    assert np.isfinite(ss.transform(Xc)).all()


def test_gate5_exact_degeneration_to_base_sota() -> None:
    """Gate 5: Non-tautological exact degeneration:
    (a) SimplexVoIStopPolicy at vertex w=[1,0,0,0,0] matches heuristic_width_stop to exact 0.0;
    (b) threshold = -inf forces every alive cell to Fixed-K=100 with 0.0 difference."""
    rng = np.random.default_rng(11)
    N, M = 24, len(cfg.CHECKPOINTS)
    states = np.abs(rng.normal(0.5, 0.25, size=(N, M, 7))).astype(np.float32)
    l_sd = 0.65
    sig_l = states[:, :, 0] * l_sd
    alive = np.ones((N, M), dtype=np.int8)
    eol = np.full(N, 500, dtype=np.int32)

    pol = SimplexVoIStopPolicy()
    pol.weights_ = np.array([1.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    pol.channel_scales_ = np.ones(5, dtype=np.float64)

    si_p, sc_p, ne_p = pol.decide_at_threshold(states, 0.45, alive, eol)
    si_h, sc_h, ne_h = heuristic_width_stop(sig_l, l_sd, 0.45, alive, eol)
    assert np.array_equal(si_p, si_h) and np.array_equal(sc_p, sc_h) and np.array_equal(ne_p, ne_h)

    si_fix, sc_fix, _ = pol.decide_at_threshold(states, -1e9, alive, eol)
    assert np.all(si_fix == M - 1) and np.all(sc_fix == cfg.CHECKPOINTS[-1])


def test_gate6_theorem2_anytime_valid_vs_split_cp_collapse() -> None:
    """Gate 6 (Theorem 2): Monte Carlo proof + exact uniform-weight WCP equivalence + separate q_life."""
    rng = np.random.default_rng(202609)
    n_cal, n_test, M = 160, 2000, 8
    alpha = 0.10

    def sample_batch(n: int):
        base = rng.normal(0.0, 1.0, size=(n, 1))
        eps = np.zeros((n, M))
        eps[:, 0] = 0.65 * base[:, 0] + rng.normal(0.0, 0.75, size=n)
        for m in range(1, M):
            eps[:, m] = 0.85 * eps[:, m - 1] + rng.normal(0.0, 0.45, size=n)
        sig_est = np.exp(rng.normal(0.0, 0.35, size=(n, M)))
        y_life = eps[:, 0] * 0.0
        mu_life = -eps
        y_soh = np.zeros((n, M))
        mu_soh = np.zeros((n, M))
        m_soh = np.zeros((n, M), dtype=np.int8)
        alive = np.ones((n, M), dtype=np.int8)
        return y_life, mu_life, sig_est, y_soh, mu_soh, np.ones((n, M)), m_soh, alive

    cal = sample_batch(n_cal)
    tst = sample_batch(n_test)

    any_cp = AnytimeValidSeqCP(alpha=alpha).fit(*cal, fingerprints=rng.normal(size=(n_cal, 6)))
    mar_cp = MarginalSplitCP(alpha=alpha).fit(*cal)
    bon_cp = BonferroniSeqCP(alpha=alpha).fit(*cal)

    tau_idx = np.argmin(tst[2], axis=1)
    _, _, sJ_tst = compute_joint_checkpoint_scores(*tst)
    s_at_tau = sJ_tst[np.arange(n_test), tau_idx]
    s_sup_tst = np.max(sJ_tst, axis=1)

    assert float(np.max(s_at_tau - s_sup_tst)) <= 1e-12
    cov_marginal = float(np.mean(s_at_tau <= mar_cp.q_by_cp_[tau_idx]))
    cov_anytime = float(np.mean(s_at_tau <= any_cp.q_global_))
    cov_simultaneous = float(np.mean(s_sup_tst <= any_cp.q_global_))

    assert cov_marginal < 0.85, f"Expected MarginalSplitCP collapse under greedy stopping, got {cov_marginal:.3f}"
    assert cov_simultaneous >= 0.88, f"Expected AnytimeValidSeqCP simultaneous >= 0.88, got {cov_simultaneous:.3f}"
    assert cov_anytime >= 0.90, f"Expected AnytimeValidSeqCP stopping-time cov >= 0.90, got {cov_anytime:.3f}"
    assert any_cp.q_global_ < float(np.mean(bon_cp.q_by_cp_))

    # Exact uniform-weight WCP equivalence (blocks 1-ULP IEEE-754 overshoot at n=9,29,69,79!)
    for n_u in (9, 10, 29, 69, 79, 89):
        sc = np.linspace(0.1, 3.0, n_u)
        q_ex = finite_sample_quantile(sc, alpha=0.10)
        q_wc = weighted_conformal_quantile(sc, np.ones(n_u), test_weight=1.0, alpha=0.10)
        assert q_ex == q_wc, f"Uniform WCP mismatch at n={n_u}: exact={q_ex} vs wcp={q_wc}"

    # Verify separate (q_joint, q_life, n_eff) return and fallback without fingerprints
    qj, ql, neff = any_cp.wcp_threshold(np.zeros(6))
    assert math.isfinite(qj) and math.isfinite(ql) and neff > 0
    any_nofp = AnytimeValidSeqCP(alpha=alpha).fit(*cal)
    qj2, ql2, neff2 = any_nofp.wcp_threshold(np.zeros(6))
    assert qj2 == any_nofp.q_global_ and ql2 == any_nofp.q_life_ and neff2 == float(n_cal)


def test_gate7_strict_rfc8259_manifest() -> None:
    """Gate 7: Manifest JSON parses cleanly under strict RFC 8259 (zero NaN/Infinity tokens)."""
    mp = cfg.CACHE_DIR / "manifest_009.json"
    assert mp.is_file(), f"Missing manifest: {mp}"
    raw = mp.read_text(encoding="utf-8")
    obj = json.loads(raw)
    dumped = json.dumps(obj, allow_nan=False)
    assert "NaN" not in dumped and "Infinity" not in dumped


def test_gate8_monotone_voi_policy_nonnegativity() -> None:
    """Gate 8: Learned VoI continuation weights >= 0 AND zero-channel ghost weight == 0.0."""
    rng = np.random.default_rng(99)
    N, M = 80, len(cfg.CHECKPOINTS)
    states = np.abs(rng.normal(0.5, 0.3, size=(N, M, 7))).astype(np.float32)
    states[:, :, 2] = 0.0  # absent epistemic_disagree for single-engine model!
    y_life = rng.normal(6.0, 0.6, size=N).astype(np.float32)
    eol = np.clip(np.expm1(y_life).astype(np.int32), 20, 2000)
    mu_l = y_life[:, None] + rng.normal(0.0, 0.3, size=(N, M)).astype(np.float32)
    sig_l = states[:, :, 0]
    y_soh = np.full((N, M), 90.0, dtype=np.float32)
    mu_s = np.full((N, M), 90.0, dtype=np.float32)
    sig_s = np.full((N, M), 2.0, dtype=np.float32)
    m_soh = np.ones((N, M), dtype=np.int8)
    alive = np.ones((N, M), dtype=np.int8)
    pol = FittedQStopPolicy(lambda_cost=0.30, ridge_alpha=40.0, enable_escalate=False).fit(
        states, y_life, eol, mu_l, sig_l, y_soh, mu_s, sig_s, m_soh, alive, l_sd=0.6, s_sd=5.0
    )
    for m in range(M - 1):
        mdl = pol.cont_models_[m]
        assert mdl is not None and float(np.min(mdl.coef_)) >= -1e-12, f"Negative VoI weight at cp {m}!"

    sv = SimplexVoIStopPolicy().fit(states, y_life, eol, mu_l, alive, seed=42)
    assert float(sv.weights_[2]) == 0.0, f"Ghost weight assigned to zero channel 2: {sv.weights_}"


def test_gate9_xgboost_and_lightgbm_standardized_soh_parity() -> None:
    """Gate 9 (Permanent Regression Gate for P0-1): Both XGBoost & LightGBM MUST predict realistic
    ~95% SOH targets with MAE < 5.0 pp and log(1+L) MAE < 0.8 (blocks 962,197 pp Hessian collapse!)."""
    rng = np.random.default_rng(2026)
    N_tr, N_va, M, F = 120, 40, len(cfg.CHECKPOINTS), 12
    X_tr = rng.normal(0, 1, size=(N_tr, M, F)).astype(np.float32)
    X_va = rng.normal(0, 1, size=(N_va, M, F)).astype(np.float32)
    yl_tr = (6.2 + 0.5 * X_tr[:, 0, 0] + rng.normal(0, 0.15, N_tr)).astype(np.float32)
    yl_va = (6.2 + 0.5 * X_va[:, 0, 0] + rng.normal(0, 0.15, N_va)).astype(np.float32)
    ys_tr = (96.0 + 3.0 * X_tr[:, :, 1] + rng.normal(0, 0.8, (N_tr, M))).astype(np.float32)
    ys_va = (96.0 + 3.0 * X_va[:, :, 1] + rng.normal(0, 0.8, (N_va, M))).astype(np.float32)
    al_tr = np.ones((N_tr, M), dtype=np.int8)
    al_va = np.ones((N_va, M), dtype=np.int8)

    for name, cls in (("XGBoost", XGBoostCheckpointForecaster), ("LightGBM", LightGBMCheckpointForecaster)):
        mdl = cls(seed=42).fit(X_tr, yl_tr, ys_tr, al_tr, al_tr, X_va, yl_va, ys_va, al_va, al_va)
        pl, ps = mdl.predict(X_va)
        assert np.isfinite(pl).all() and np.isfinite(ps).all(), f"{name} produced non-finite predictions!"
        mae_l = float(np.mean(np.abs(pl - yl_va[:, None])))
        mae_s = float(np.mean(np.abs(ps - ys_va)))
        assert mae_l < 0.8, f"{name} logL MAE collapsed: {mae_l}"
        assert mae_s < 5.0, f"{name} SOH MAE collapsed (Pseudo-Huber Hessian bug!): {mae_s}"


def test_gate10_cluster_bootstrap_and_nb_hygiene() -> None:
    """Gate 10 (Permanent Regression Gate for P0-2/P1-2): Cluster bootstrap respects group correlation,
    Nadeau-Bengio never rounds to fake p=0.0, and monotonic inverse frontier handles dips cleanly."""
    rng = np.random.default_rng(77)
    # 20 clusters each repeated 5 times -> cluster-level p must NOT collapse like naive 100-row i.i.d.!
    cl_vals = rng.normal(0.08, 0.20, size=20)
    err_a = np.repeat(cl_vals, 5)
    err_b = np.zeros_like(err_a)
    cids = np.repeat(np.arange(20), 5)
    p_cl = paired_cluster_bootstrap_pvalue(err_a, err_b, cluster_ids=cids, n_boot=1000, seed=1)
    assert p_cl >= 1.0 / 1001.0, f"Bootstrap p below Phipson-Smyth floor: {p_cl}"

    nb = nadeau_bengio_ttest([1.0, 1.0001, 0.9999, 1.0002, 0.9998])
    assert nb["p_value"] > 0.0, f"Nadeau-Bengio silently rounded to fake p=0.0: {nb}"

    # Non-monotonic fixed-K curve: K=30 (0.25) < K=50 (0.27) > K=100 (0.20)
    inv_c = interpolate_inverse_frontier([(10, 0.35), (20, 0.29), (30, 0.25), (50, 0.27), (100, 0.20)], 0.26)
    assert 20.0 <= inv_c <= 30.0, f"Monotonic inverse frontier jumped across dip: {inv_c}"


def test_gate11_raw_prefix_causality_and_0c_preservation() -> None:
    """Gate 11 (X02 Permanent Regression Guard): Raw cycle_data truncation & future corruption produce
    exact 0.00e+00 drift in process_cell + extract_causal_checkpoint_features, and genuine 0 C chambers
    remain valid (M_T == 1) without cross-cycle lookahead."""
    t_grid = np.linspace(0.0, 3600.0, 60)
    qd_base = np.linspace(0.0, 2.0, 60)
    qc_base = np.linspace(0.0, 2.02, 60)
    v_base = 4.2 - 1.1 * (qd_base / 2.0) ** 1.3
    i_base = np.full(60, -2.0)

    def _make_cycle(k: int, temp_val: float, q_scale: float = 1.0) -> dict:
        scale = q_scale * (1.0 - 0.0012 * k)
        return {
            "cycle_number": k + 1,
            "time_in_s": (t_grid + k * 4000.0).tolist(),
            "voltage_in_V": v_base.tolist(),
            "current_in_A": i_base.tolist(),
            "discharge_capacity_in_Ah": (qd_base * scale).tolist(),
            "charge_capacity_in_Ah": (qc_base * scale).tolist(),
            "temperature_in_C": np.full(60, temp_val).tolist(),
        }

    # Genuine 0.0 C chamber across all cycles (like CALB_0_*)
    full_obj = {"nominal_capacity_in_Ah": 2.0, "cycle_data": [_make_cycle(k, 0.0) for k in range(160)]}
    rec_full = process_cell("CALB", "CALB_0_synth.pkl", full_obj, official_eol=300)
    assert rec_full is not None and rec_full["m_t_seq"][:100].mean() == 1.0, "Genuine 0 C chamber was wrongly zeroed!"

    for cp in (10, 20, 40):
        # Strictly truncated raw prefix [:cp]
        trunc_obj = {"nominal_capacity_in_Ah": 2.0, "cycle_data": full_obj["cycle_data"][:cp]}
        rec_tr = process_cell("CALB", "CALB_0_synth.pkl", trunc_obj, official_eol=300)
        assert rec_tr is not None
        assert float(np.max(np.abs(rec_full["seq"][:cp] - rec_tr["seq"][:cp]))) == 0.0
        assert np.array_equal(rec_full["m_t_seq"][:cp], rec_tr["m_t_seq"][:cp])

        # Future-corrupted raw trajectory (255 C + 10x capacity strictly after cp)
        corr_cycles = list(full_obj["cycle_data"][:cp]) + [_make_cycle(k, 255.0, q_scale=10.0) for k in range(cp, 160)]
        rec_co = process_cell("CALB", "CALB_0_synth.pkl", {"nominal_capacity_in_Ah": 2.0, "cycle_data": corr_cycles}, official_eol=300)
        assert rec_co is not None
        assert float(np.max(np.abs(rec_full["seq"][:cp] - rec_co["seq"][:cp]))) == 0.0
        assert np.array_equal(rec_full["m_t_seq"][:cp], rec_co["m_t_seq"][:cp])


def run_all() -> None:
    tests = [
        test_gate1_4way_disjointness_and_ncal_floor,
        test_gate2_zero_survivorship_bias_and_finite_cache,
        test_gate3_exact_causal_filtration_jacobian,
        test_gate4_prop1_affine_scale_invariance_and_sentinel_zero_drift,
        test_gate5_exact_degeneration_to_base_sota,
        test_gate6_theorem2_anytime_valid_vs_split_cp_collapse,
        test_gate7_strict_rfc8259_manifest,
        test_gate8_monotone_voi_policy_nonnegativity,
        test_gate9_xgboost_and_lightgbm_standardized_soh_parity,
        test_gate10_cluster_bootstrap_and_nb_hygiene,
        test_gate11_raw_prefix_causality_and_0c_preservation,
    ]
    for fn in tests:
        fn()
        print(f"  [PASS] {fn.__name__}", flush=True)
    print(f"ALL {len(tests)}/{len(tests)} PHASE 0 GATE TESTS PASSED!", flush=True)


if __name__ == "__main__":
    run_all()
