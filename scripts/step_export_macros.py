#!/usr/bin/env python3
"""Export the numerical macros and LaTeX tables for ActiveBatt-Agent.

Inputs
  - data/results_009/stage4_full_results.json
  - data/results_009/stage5_x01_x02_provenance_audit.json
  - data/results_009/stage6_revision_experiments.json
  - data/results_009/rev_dual_units/cv_7lab_*.npz (exact post-0C external Fixed-ENS curve)
  - data/cache_009/cache_009_activebatt.npz
  - manifests/qwen_reference.json when replaying archived results
  - Live model parameter counts from src/models.py and src/baselines_full.py

Generates:
  - exports/macros_009.tex  (100% pure-letter ^[A-Za-z]+$)
  - exports/tables/tab0_nomenclature.tex
  - exports/tables/tab1_datasets.tex
  - exports/tables/tab2_pareto_nauc.tex
  - exports/tables/tab3_early_budget.tex
  - exports/tables/tab4_conformal_fittedq.tex
  - exports/tables/tab5_ablations_and_timing.tex
  - exports/tables/tab6_external_and_llm.tex
"""

from __future__ import annotations

import glob
import json
import re
import sys
from pathlib import Path
from typing import Dict

import numpy as np

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))
if str(CODE_DIR / "src") not in sys.path:
    sys.path.insert(0, str(CODE_DIR / "src"))
if str(CODE_DIR / "scripts") not in sys.path:
    sys.path.insert(0, str(CODE_DIR / "scripts"))

from src.llm_meta_strategist import ablation_inputs
from src import activebatt_config as cfg  # noqa: E402
from src.baselines_full import CausalGRUForecaster, CausalResMLP, CausalXLSTMForecaster  # noqa: E402
from src.models import CausalModernTCN, DetachedNeuralScaleHead  # noqa: E402

SUB_DIR = cfg.WORKSPACE / "exports"
TABLES_DIR = SUB_DIR / "tables"
MACROS_PATH = SUB_DIR / "macros_009.tex"


def _add_macro(macros: Dict[str, str], name: str, value: str) -> None:
    if not re.fullmatch(r"[A-Za-z]+", name):
        raise ValueError(f"Illegal non-pure-letter macro name: \\{name}")
    if name in macros:
        raise ValueError(f"Duplicate macro name: \\{name}")
    macros[name] = value


def _esc(s: str) -> str:
    return s.replace("_", r"\_")


def count_params(model) -> int:
    return int(sum(p.numel() for p in model.parameters()))


def _bmin(val: float, best: float, fmt: str) -> str:
    s = format(val, fmt)
    return f"\\textbf{{{s}}}" if abs(val - best) < 1e-12 else s


def compute_post0c_ext_fixed(cache: dict, rev_dir: Path) -> Dict[int, Dict[str, float]]:
    y_ext = np.asarray(cache["ext_y_life"], dtype=np.float64)
    eol_ext = np.asarray(cache["ext_eol_cycle"], dtype=np.float64)
    files = sorted(glob.glob(str(rev_dir / "cv_7lab_*.npz")))
    assert len(files) == 25, f"Expected 25 cv_7lab rev units, got {len(files)}"
    out: Dict[int, Dict[str, float]] = {}
    for ci, cp in enumerate(cfg.CHECKPOINTS):
        maes, cycs = [], []
        for fp in files:
            d = np.load(fp)
            mu = d["ml_e"][:, ci]
            nat = cp >= eol_ext
            maes.append(float(np.mean(np.where(nat, 0.0, np.abs(mu - y_ext)))))
            cycs.append(float(np.mean(np.minimum(cp, eol_ext))))
        out[int(cp)] = {"mean_cycles": float(np.mean(cycs)), "logL_mae": float(np.mean(maes))}
    return out


def main() -> None:
    res = json.loads((cfg.RESULTS_DIR / "stage4_full_results.json").read_text(encoding="utf-8"))
    s5 = json.loads((cfg.RESULTS_DIR / "stage5_x01_x02_provenance_audit.json").read_text(encoding="utf-8"))
    s6 = json.loads((cfg.RESULTS_DIR / "stage6_revision_experiments.json").read_text(encoding="utf-8"))
    cache = dict(np.load(cfg.CACHE_DIR / "cache_009_activebatt.npz", allow_pickle=True))
    ext_fx_post = compute_post0c_ext_fixed(cache, cfg.RESULTS_DIR / "rev_dual_units")

    SUB_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    cv = res["cv_7lab"]
    grp = res["group_5lab"]
    cv20 = cv["budget_showdowns"]["budget_20cyc"]
    gr20 = grp["budget_showdowns"]["budget_20cyc"]

    s6_cv = s6["cv_7lab"]
    s6_gr = s6["group_5lab"]
    ext6 = s6_cv["x04_x07_x12_external_6lab"]
    prov = s5["per_dataset_provenance"]

    # Live parameter counts from actual PyTorch modules
    n_seq_ch = int(cfg.N_SEQ_CHANNELS)
    n_tab_feat = 51
    p_tcn = count_params(CausalModernTCN(n_seq_ch))
    p_gru = count_params(CausalGRUForecaster(n_seq_ch))
    p_xlstm = count_params(CausalXLSTMForecaster(n_seq_ch))
    p_resmlp = count_params(CausalResMLP(n_tab_feat))
    p_sc_single = count_params(DetachedNeuralScaleHead(n_tab_feat))
    p_sc_ens = count_params(DetachedNeuralScaleHead(n_tab_feat + 1))

    # Live corpus stats from cache + Stage 5 provenance
    int_labs = cache["int_lab"]
    ext_labs = cache["ext_lab"]
    all_labs = np.concatenate([int_labs, ext_labs])
    all_eol = np.concatenate([cache["int_eol_cycle"], cache["ext_eol_cycle"]])
    all_qnom = np.concatenate([cache["int_q_nom"], cache["ext_q_nom"]])
    all_xseq = np.concatenate([cache["int_X_seq"], cache["ext_X_seq"]], axis=0)
    scv = cache["int_splits_cv"]
    sgr = cache["int_splits_group"]
    int_grps = cache["int_group"]
    m_grp_el = sgr[0] >= 0

    n_int = int(len(int_labs))
    n_ext = int(len(ext_labs))
    n_total = n_int + n_ext
    n_grp_cells = int(m_grp_el.sum())
    n_grp_groups = int(len(np.unique(int_grps[m_grp_el])))
    n_short_100 = int((all_eol <= 100).sum())
    q_min_ah = float(np.min(all_qnom))
    q_max_ah = float(np.max(all_qnom))
    cap_ratio = q_max_ah / q_min_ah
    cap_decades = float(np.log10(cap_ratio))

    soh_tot_int = sum(int(prov[lv]["soh_total_valid"]) for lv in cfg.INTERNAL_LABS)
    soh_tot_ext = sum(int(prov[lv]["soh_total_valid"]) for lv in cfg.EXTERNAL_LABS)
    soh_clip_hi_ext = sum(int(prov[lv]["soh_clip_hi"]) for lv in cfg.EXTERNAL_LABS)
    soh_clip_int = sum(int(prov[lv]["soh_clip_hi"]) + int(prov[lv]["soh_clip_lo"]) for lv in cfg.INTERNAL_LABS)
    extrap_int = sum(int(prov[lv]["eol_extrapolated_count"]) for lv in cfg.INTERNAL_LABS)
    extrap_ext = sum(int(prov[lv]["eol_extrapolated_count"]) for lv in cfg.EXTERNAL_LABS)

    macros: Dict[str, str] = {}

    # 1. Corpus, Provenance (X01/X02), Hardware, Parameter Counts
    _add_macro(macros, "RawPklCells", f"{int(s5['total_raw_pkls_across_13_datasets']):,}")
    _add_macro(macros, "DroppedNoLabel", f"{int(s5['total_dropped_missing_label'])}")
    _add_macro(macros, "TotalCells", f"{n_total}")
    _add_macro(macros, "InternalCells", f"{n_int}")
    _add_macro(macros, "ExternalCells", f"{n_ext}")
    _add_macro(macros, "GroupCells", f"{n_grp_cells}")
    _add_macro(macros, "GroupUniqueCount", f"{n_grp_groups}")
    _add_macro(macros, "ShortLifeCells", f"{n_short_100}")
    _add_macro(macros, "ExtrapIntCells", f"{extrap_int}")
    _add_macro(macros, "ExtrapExtCells", f"{extrap_ext}")
    _add_macro(macros, "CalbExtrapCells", f"{int(prov['CALB']['eol_extrapolated_count'])}")
    _add_macro(macros, "CalbTotalCells", f"{int(prov['CALB']['kept_count'])}")
    # The study's CALB_0_ protocol uses measured 0 C temperatures.
    zero_count = sum(str(cid).startswith("CALB_0_") and bool(np.any(mask))
                     for cid, mask in zip(cache["ext_cell_id"], cache["ext_m_t_seq"]))
    _add_macro(macros, "CalbRestoredZeroC", str(zero_count))
    _add_macro(macros, "RawCausalityCells", f"{int(s5['x02_raw_prefix_causality_test']['n_real_cells_tested'])}")
    _add_macro(macros, "SohTotalInt", f"{soh_tot_int:,}")
    _add_macro(macros, "SohTotalExt", f"{soh_tot_ext:,}")
    _add_macro(macros, "SohClipInt", f"{soh_clip_int}")
    _add_macro(macros, "SohClipHiExt", f"{soh_clip_hi_ext}")
    _add_macro(macros, "CapMinMah", f"{q_min_ah * 1e3:.2f}")
    _add_macro(macros, "CapMaxAh", f"{q_max_ah:.0f}")
    _add_macro(macros, "CapSpanSci", f"{cap_ratio / 1e5:.2f}")
    _add_macro(macros, "CapSpanDecades", f"{cap_decades:.2f}")
    _add_macro(macros, "MinCalFloor", "10")
    _add_macro(macros, "BootstrapB", f"{int(res['n_boot']):,}")
    _add_macro(macros, "TotalRuns", f"{int(cv['n_units']) + int(grp['n_units'])}")
    _add_macro(macros, "ParamsTCN", f"{p_tcn:,}")
    _add_macro(macros, "ParamsGRU", f"{p_gru:,}")
    _add_macro(macros, "ParamsXLSTM", f"{p_xlstm:,}")
    _add_macro(macros, "ParamsResMLP", f"{p_resmlp:,}")
    _add_macro(macros, "ParamsScaleSingle", f"{p_sc_single:,}")
    _add_macro(macros, "ParamsScaleEns", f"{p_sc_ens:,}")
    qwen = s6.get("qwen_provenance") or ablation_inputs(cfg.WORKSPACE)
    peak_mib = float(qwen["device_peak_mib"])
    _add_macro(macros, "PeakGpuMib", f"{peak_mib:.1f}")
    _add_macro(macros, "PeakGpuGib", f"{peak_mib / 1024.0:.2f}")
    _add_macro(macros, "PeakGpuDecGb", f"{peak_mib * (1024.0 ** 2) / 1e9:.2f}")

    # 2. Integrated Normalized Pareto AUC [10, 60] (X08 + N05)
    single_fixed_keys = ("fixed_lgb", "fixed_xgb", "fixed_resmlp", "fixed_tcn", "fixed_xlstm", "fixed_gru")
    _add_macro(macros, "CvAucFittedQ", f"{cv['pareto_auc_10_60']['active_ens_fittedq']['mean']:.4f}")
    _add_macro(macros, "CvAucFittedQStd", f"{cv['pareto_auc_10_60']['active_ens_fittedq']['std']:.4f}")
    _add_macro(macros, "CvAucSimplex", f"{cv['pareto_auc_10_60']['active_ens']['mean']:.4f}")
    _add_macro(macros, "CvAucHeur", f"{cv['pareto_auc_10_60']['heuristic_ens']['mean']:.4f}")
    _add_macro(macros, "CvAucFixedEns", f"{cv['pareto_auc_10_60']['fixed_ens']['mean']:.4f}")
    _add_macro(macros, "CvAucSingleLo", f"{min(cv['pareto_auc_10_60'][k]['mean'] for k in single_fixed_keys):.4f}")
    _add_macro(macros, "CvAucSingleHi", f"{max(cv['pareto_auc_10_60'][k]['mean'] for k in single_fixed_keys):.4f}")
    _add_macro(macros, "GrpAucFittedQ", f"{grp['pareto_auc_10_60']['active_ens_fittedq']['mean']:.4f}")
    _add_macro(macros, "GrpAucFittedQStd", f"{grp['pareto_auc_10_60']['active_ens_fittedq']['std']:.4f}")
    _add_macro(macros, "GrpAucSimplex", f"{grp['pareto_auc_10_60']['active_ens']['mean']:.4f}")
    _add_macro(macros, "GrpAucHeur", f"{grp['pareto_auc_10_60']['heuristic_ens']['mean']:.4f}")
    _add_macro(macros, "GrpAucFixedEns", f"{grp['pareto_auc_10_60']['fixed_ens']['mean']:.4f}")
    _add_macro(macros, "GrpAucSingleLo", f"{min(grp['pareto_auc_10_60'][k]['mean'] for k in single_fixed_keys):.4f}")
    _add_macro(macros, "GrpAucSingleHi", f"{max(grp['pareto_auc_10_60'][k]['mean'] for k in single_fixed_keys):.4f}")
    _add_macro(macros, "CvAucNbEnsRawP", f"{s6['x08_nauc_holm_7family']['cv_7lab']['raw']['ens']:.4f}")
    _add_macro(macros, "GrpAucNbEnsRawP", f"{s6['x08_nauc_holm_7family']['group_5lab']['raw']['ens']:.4f}")
    _add_macro(macros, "CvAucHolmMinP", f"{min(s6['x08_nauc_holm_7family']['cv_7lab']['holm_7family'].values()):.4f}")
    _add_macro(macros, "GrpAucHolmMinP", f"{min(s6['x08_nauc_holm_7family']['group_5lab']['holm_7family'].values()):.4f}")

    # 3. Confirmatory Dev-Frozen FittedQ (<=20c & <=30c, X03/X06/X08/X10)
    cv_fq20_a = s6_cv["x04_x05_fittedq_frozen20_calibrators"]["anytime_valid_cp"]
    gr_fq20_a = s6_gr["x04_x05_fittedq_frozen20_calibrators"]["anytime_valid_cp"]
    cv_fq30_a = s6_cv["x04_x05_fittedq_frozen30_calibrators"]["anytime_valid_cp"]
    gr_fq30_a = s6_gr["x04_x05_fittedq_frozen30_calibrators"]["anytime_valid_cp"]
    cv_fk20_d = s6_cv["x05_fixed_ens_dedicated_vs_shared_cp"]["K20_dedicated_cp"]
    gr_fk20_d = s6_gr["x05_fixed_ens_dedicated_vs_shared_cp"]["K20_dedicated_cp"]
    cv_hr = s6_cv["x10_channel_hours_vs_cycles"]
    gr_hr = s6_gr["x10_channel_hours_vs_cycles"]
    cv_b = s6_cv["x08_paired_bootstrap_95ci"]
    gr_b = s6_gr["x08_paired_bootstrap_95ci"]

    _add_macro(macros, "CvFrzFqDevCyc", f"{s6_cv['x03_frozen_dev_budget_audit']['fittedq_cap20']['dev_oof_mean_cycles']:.2f}")
    _add_macro(macros, "CvFrzFqCyc", f"{cv_fq20_a['mean_cycles']:.2f}")
    _add_macro(macros, "CvFrzFqCycSd", f"{s6_cv['x03_frozen_dev_budget_audit']['fittedq_cap20']['outer_test_fold_sd_cycles']:.2f}")
    _add_macro(macros, "CvFrzFqMae", f"{cv_fq20_a['logL_mae']:.4f}")
    _add_macro(macros, "CvFrzFqPredMae", f"{cv_fq20_a['pred_only_logL_mae']:.4f}")
    _add_macro(macros, "CvFrzFqNatPct", f"{cv_fq20_a['nat_eol_pct']:.2f}")
    _add_macro(macros, "CvFrzFqRulErr", f"{cv_fq20_a['life_norm_rul_err_pct']:.2f}")
    _add_macro(macros, "CvFrzFqSoh", f"{cv_fq20_a['soh_mae_pp']:.3f}")
    _add_macro(macros, "CvFrzEnsMae", f"{cv_fk20_d['logL_mae']:.4f}")
    _add_macro(macros, "CvFrzEnsPredMae", f"{cv_fk20_d['pred_only_logL_mae']:.4f}")
    _add_macro(macros, "CvFrzEnsSohCom", f"{s6_cv['x06_common_horizon_soh']['fixedK20_soh_mae_on_common']:.3f}")
    _add_macro(macros, "CvFrzFqVsEnsDiff", f"{cv_b['fq20_frozen_vs_fixed_ens_K20']['mean_diff']:+.4f}")
    _add_macro(macros, "CvFrzFqVsEnsP", f"{cv_b['fq20_frozen_vs_fixed_ens_K20']['p_value']:.4f}")
    _add_macro(macros, "CvFrzFqVsRandDiff", f"{cv_b['fq20_frozen_vs_matched_random_stop']['mean_diff']:+.4f}")
    _add_macro(macros, "CvFrzFqVsRandP", f"{cv_b['fq20_frozen_vs_matched_random_stop']['p_value']:.4f}")
    _add_macro(macros, "CvFrzRandMae", f"{s6_cv['x09_state_and_random_ablations']['matched_dist_random_stop']['frozen20_mae']:.4f}")
    _add_macro(macros, "CvFrzFqHr", f"{cv_hr['fq20_mean_hours']:.2f}")
    _add_macro(macros, "CvFrzEnsHr", f"{cv_hr['fixed_ens_K20_mean_hours']:.2f}")
    _add_macro(macros, "CvFrzFqCycSavPct", f"{cv_hr['equal_mae_cycle_savings_vs_ens_pct']:.1f}")
    _add_macro(macros, "CvFrzFqHrSavPct", f"{cv_hr['equal_mae_hour_savings_vs_ens_pct']:.1f}")
    _add_macro(macros, "CvFrzFqThirtyCyc", f"{cv_fq30_a['mean_cycles']:.2f}")
    _add_macro(macros, "CvFrzFqThirtyMae", f"{cv_fq30_a['logL_mae']:.4f}")
    _add_macro(macros, "CvFrzFqThirtyP", f"{cv_b['fq30_frozen_vs_fixed_ens_K30']['p_value']:.4f}")

    _add_macro(macros, "GrpFrzFqDevCyc", f"{s6_gr['x03_frozen_dev_budget_audit']['fittedq_cap20']['dev_oof_mean_cycles']:.2f}")
    _add_macro(macros, "GrpFrzFqCyc", f"{gr_fq20_a['mean_cycles']:.2f}")
    _add_macro(macros, "GrpFrzFqCycSd", f"{s6_gr['x03_frozen_dev_budget_audit']['fittedq_cap20']['outer_test_fold_sd_cycles']:.2f}")
    _add_macro(macros, "GrpFrzFqMae", f"{gr_fq20_a['logL_mae']:.4f}")
    _add_macro(macros, "GrpFrzFqPredMae", f"{gr_fq20_a['pred_only_logL_mae']:.4f}")
    _add_macro(macros, "GrpFrzFqNatPct", f"{gr_fq20_a['nat_eol_pct']:.2f}")
    _add_macro(macros, "GrpFrzFqRulErr", f"{gr_fq20_a['life_norm_rul_err_pct']:.2f}")
    _add_macro(macros, "GrpFrzFqSoh", f"{gr_fq20_a['soh_mae_pp']:.3f}")
    _add_macro(macros, "GrpFrzEnsMae", f"{gr_fk20_d['logL_mae']:.4f}")
    _add_macro(macros, "GrpFrzEnsPredMae", f"{gr_fk20_d['pred_only_logL_mae']:.4f}")
    _add_macro(macros, "GrpFrzEnsSohCom", f"{s6_gr['x06_common_horizon_soh']['fixedK20_soh_mae_on_common']:.3f}")
    _add_macro(macros, "GrpFrzFqVsEnsDiff", f"{gr_b['fq20_frozen_vs_fixed_ens_K20']['mean_diff']:+.4f}")
    _add_macro(macros, "GrpFrzFqVsEnsP", f"{gr_b['fq20_frozen_vs_fixed_ens_K20']['p_value']:.4f}")
    _add_macro(macros, "GrpFrzFqVsEnsPct", f"{100.0 * (1.0 - gr_fq20_a['logL_mae'] / gr_fk20_d['logL_mae']):.1f}")
    _add_macro(macros, "GrpFrzFqVsRandDiff", f"{gr_b['fq20_frozen_vs_matched_random_stop']['mean_diff']:+.4f}")
    _add_macro(macros, "GrpFrzFqVsRandP", f"{gr_b['fq20_frozen_vs_matched_random_stop']['p_value']:.4f}")
    _add_macro(macros, "GrpFrzRandMae", f"{s6_gr['x09_state_and_random_ablations']['matched_dist_random_stop']['frozen20_mae']:.4f}")
    _add_macro(macros, "GrpFrzFqHr", f"{gr_hr['fq20_mean_hours']:.2f}")
    _add_macro(macros, "GrpFrzEnsHr", f"{gr_hr['fixed_ens_K20_mean_hours']:.2f}")
    _add_macro(macros, "GrpFrzFqCycSavPct", f"{gr_hr['equal_mae_cycle_savings_vs_ens_pct']:.1f}")
    _add_macro(macros, "GrpFrzFqHrSavPct", f"{gr_hr['equal_mae_hour_savings_vs_ens_pct']:.1f}")
    _add_macro(macros, "GrpFrzFqThirtyCyc", f"{gr_fq30_a['mean_cycles']:.2f}")
    _add_macro(macros, "GrpFrzFqThirtyMae", f"{gr_fq30_a['logL_mae']:.4f}")
    _add_macro(macros, "GrpFrzFqThirtyP", f"{gr_b['fq30_frozen_vs_fixed_ens_K30']['p_value']:.4f}")

    # Stage 4 7-engine sweep parity macros (exact ranges fixing N06/N07!)
    s4_singles = ("lgb", "xgb", "resmlp", "tcn", "xlstm", "gru")
    s4_all7 = ("ens",) + s4_singles
    _add_macro(macros, "CvSFourFqCyc", f"{cv20['active_ens_fittedq']['mean_cycles']:.2f}")
    _add_macro(macros, "CvSFourFqMae", f"{cv20['active_ens_fittedq']['logL_mae']:.4f}")
    _add_macro(macros, "CvSFourFqVsEnsHolmP", f"{cv20['fittedq_bootstrap_p_holm']['vs_fixed_ens_K20']:.4f}")
    _add_macro(macros, "GrpSFourFqCyc", f"{gr20['active_ens_fittedq']['mean_cycles']:.2f}")
    _add_macro(macros, "GrpSFourFqMae", f"{gr20['active_ens_fittedq']['logL_mae']:.4f}")
    _add_macro(macros, "GrpSFourFqVsEnsHolmP", f"{gr20['fittedq_bootstrap_p_holm']['vs_fixed_ens_K20']:.4f}")
    _add_macro(macros, "GrpSFourFqVsEnsDropPct", f"{100.0 * (1.0 - gr20['active_ens_fittedq']['logL_mae'] / grp['fixed_baselines']['ens']['20']['logL_mae']):.1f}")
    _add_macro(macros, "CvSvSavAllLo", f"{min(cv20[f'vs_fixed_{e}']['cycle_savings_pct'] for e in s4_all7):.1f}")
    _add_macro(macros, "CvSvSavSingleLo", f"{min(cv20[f'vs_fixed_{e}']['cycle_savings_pct'] for e in s4_singles):.1f}")
    _add_macro(macros, "CvSvSavHi", f"{max(cv20[f'vs_fixed_{e}']['cycle_savings_pct'] for e in s4_all7):.1f}")
    _add_macro(macros, "GrpSvSavAllLo", f"{min(gr20[f'vs_fixed_{e}']['cycle_savings_pct'] for e in s4_all7):.1f}")
    _add_macro(macros, "GrpSvSavSingleLo", f"{min(gr20[f'vs_fixed_{e}']['cycle_savings_pct'] for e in s4_singles):.1f}")
    _add_macro(macros, "GrpSvSavHi", f"{max(gr20[f'vs_fixed_{e}']['cycle_savings_pct'] for e in s4_all7):.1f}")
    max_proxy = max(gr20[f"vs_fixed_{e}"]["fixed_cycles_for_equal_mae"] / gr20["active_ens"]["mean_cycles"] for e in s4_all7)
    _add_macro(macros, "MaxCycleProxy", f"{max_proxy:.2f}")

    # 4. Conformal Calibration Suite UNIFIED ON PRIMARY FittedQ (X04/X05, M09/M13/M14/M27)
    cv_c = s6_cv["x04_x05_fittedq_frozen20_calibrators"]
    gr_c = s6_gr["x04_x05_fittedq_frozen20_calibrators"]
    cv_w_comp = 100.0 * (1.0 - cv_c["anytime_valid_cp"]["w90_life_logL"] / cv_c["bonferroni_8cp"]["w90_life_logL"])
    gr_w_comp = 100.0 * (1.0 - gr_c["anytime_valid_cp"]["w90_life_logL"] / gr_c["bonferroni_8cp"]["w90_life_logL"])
    min_split_grp = min(v["worst_lab_picp90_pct"] for v in grp["agent_sweep"]["active_ens_marginal_cp"].values())

    _add_macro(macros, "MaxSplitCollapseMin", f"{min_split_grp:.2f}")
    _add_macro(macros, "MaxSplitCollapseDrop", f"{90.0 - min_split_grp:.1f}")
    _add_macro(macros, "CvFqMarWorstJoint", f"{cv_c['marginal_cp']['worst_lab_picp90_pct']:.2f}")
    _add_macro(macros, "GrpFqMarWorstJoint", f"{gr_c['marginal_cp']['worst_lab_picp90_pct']:.2f}")
    _add_macro(macros, "CvFqPolJoint", f"{cv_c['policy_specific_cp']['joint_picp90_pct']:.2f}")
    _add_macro(macros, "CvFqPolWorstJoint", f"{cv_c['policy_specific_cp']['worst_lab_picp90_pct']:.2f}")
    _add_macro(macros, "CvFqPolWidth", f"{cv_c['policy_specific_cp']['w90_life_logL']:.4f}")
    _add_macro(macros, "CvFqDedFixedWidth", f"{cv_fk20_d['w90_life_logL']:.4f}")
    _add_macro(macros, "CvFqPolVsDedPct", f"{100.0 * (1.0 - cv_c['policy_specific_cp']['w90_life_logL'] / cv_fk20_d['w90_life_logL']):.1f}")
    _add_macro(macros, "CvFqAnyJoint", f"{cv_c['anytime_valid_cp']['joint_picp90_pct']:.2f}")
    _add_macro(macros, "CvFqAnyPredJoint", f"{cv_c['anytime_valid_cp']['pred_only_joint_picp90_pct']:.2f}")
    _add_macro(macros, "CvFqAnyWorstJoint", f"{cv_c['anytime_valid_cp']['worst_lab_picp90_pct']:.2f}")
    _add_macro(macros, "CvFqAnySnlJoint", f"{cv_c['anytime_valid_cp']['per_lab']['SNL']['joint_picp90_full_pct']:.2f}")
    _add_macro(macros, "CvFqAnyWidth", f"{cv_c['anytime_valid_cp']['w90_life_logL']:.4f}")
    _add_macro(macros, "CvFqAnyWinkler", f"{cv_c['anytime_valid_cp']['winkler90_life']:.4f}")
    _add_macro(macros, "CvFqMondWorstJoint", f"{cv_c['mondrian_anytime']['worst_lab_picp90_pct']:.2f}")
    _add_macro(macros, "CvFqBonfWidth", f"{cv_c['bonferroni_8cp']['w90_life_logL']:.4f}")
    _add_macro(macros, "CvFqWidthCompPct", f"{cv_w_comp:.1f}")
    _add_macro(macros, "CvFqWidthCompP", f"{s6_cv['x05_width_nb_tests_fittedq20']['bonferroni_minus_anytime']['p_value']:.4f}")
    _add_macro(macros, "CvFqWidthTax", f"{s6_cv['x05_width_nb_tests_fittedq20']['anytime_minus_policy_specific']['mean_diff']:.4f}")
    _add_macro(macros, "CvFqWidthTaxP", f"{s6_cv['x05_width_nb_tests_fittedq20']['anytime_minus_policy_specific']['p_value']:.4f}")

    _add_macro(macros, "GrpFqPolJoint", f"{gr_c['policy_specific_cp']['joint_picp90_pct']:.2f}")
    _add_macro(macros, "GrpFqPolWorstJoint", f"{gr_c['policy_specific_cp']['worst_lab_picp90_pct']:.2f}")
    _add_macro(macros, "GrpFqPolWidth", f"{gr_c['policy_specific_cp']['w90_life_logL']:.4f}")
    _add_macro(macros, "GrpFqDedFixedWidth", f"{gr_fk20_d['w90_life_logL']:.4f}")
    _add_macro(macros, "GrpFqPolVsDedPct", f"{100.0 * (1.0 - gr_c['policy_specific_cp']['w90_life_logL'] / gr_fk20_d['w90_life_logL']):.1f}")
    _add_macro(macros, "GrpFqAnyJoint", f"{gr_c['anytime_valid_cp']['joint_picp90_pct']:.2f}")
    _add_macro(macros, "GrpFqAnyPredJoint", f"{gr_c['anytime_valid_cp']['pred_only_joint_picp90_pct']:.2f}")
    _add_macro(macros, "GrpFqAnyWorstJoint", f"{gr_c['anytime_valid_cp']['worst_lab_picp90_pct']:.2f}")
    _add_macro(macros, "GrpFqAnySnlJoint", f"{gr_c['anytime_valid_cp']['per_lab']['SNL']['joint_picp90_full_pct']:.2f}")
    _add_macro(macros, "GrpFqAnyWidth", f"{gr_c['anytime_valid_cp']['w90_life_logL']:.4f}")
    _add_macro(macros, "GrpFqMondWorstJoint", f"{gr_c['mondrian_anytime']['worst_lab_picp90_pct']:.2f}")
    _add_macro(macros, "GrpFqBonfWidth", f"{gr_c['bonferroni_8cp']['w90_life_logL']:.4f}")
    _add_macro(macros, "GrpFqWidthCompPct", f"{gr_w_comp:.1f}")
    _add_macro(macros, "GrpFqWidthCompP", f"{s6_gr['x05_width_nb_tests_fittedq20']['bonferroni_minus_anytime']['p_value']:.4f}")
    _add_macro(macros, "GrpFqWidthTax", f"{s6_gr['x05_width_nb_tests_fittedq20']['anytime_minus_policy_specific']['mean_diff']:.4f}")
    _add_macro(macros, "GrpFqWidthTaxP", f"{s6_gr['x05_width_nb_tests_fittedq20']['anytime_minus_policy_specific']['p_value']:.4f}")

    # 5. Component Ablations, Full E2E Latency & 25-Run Multi-Fold XAI (X09/X10/X11)
    p1_ab = s6["x09_prop1_representation_ablation"]
    _add_macro(macros, "PropInvCvMae", f"{p1_ab['prop1_invariant']['cv_K20_logL_mae']:.4f}")
    _add_macro(macros, "PropRawCvMae", f"{p1_ab['raw_dimensional']['cv_K20_logL_mae']:.4f}")
    _add_macro(macros, "PropInvExtMae", f"{p1_ab['prop1_invariant']['ext_6lab_K20_logL_mae']:.4f}")
    _add_macro(macros, "PropRawExtMae", f"{p1_ab['raw_dimensional']['ext_6lab_K20_logL_mae']:.4f}")
    _add_macro(macros, "PropInvExtDropPct", f"{100.0 * (1.0 - p1_ab['prop1_invariant']['ext_6lab_K20_logL_mae'] / p1_ab['raw_dimensional']['ext_6lab_K20_logL_mae']):.1f}")
    _add_macro(macros, "PropInvNaMae", f"{p1_ab['prop1_invariant']['ext_NAion_K20_logL_mae']:.4f}")
    _add_macro(macros, "PropRawNaMae", f"{p1_ab['raw_dimensional']['ext_NAion_K20_logL_mae']:.4f}")
    _add_macro(macros, "PropInvNaMult", f"{p1_ab['raw_dimensional']['ext_NAion_K20_logL_mae'] / p1_ab['prop1_invariant']['ext_NAion_K20_logL_mae']:.1f}")

    lat6 = s6["x10_end_to_end_cpu_latency"]
    _add_macro(macros, "EtoECpuMeanMs", f"{lat6['full_end_to_end_fittedq']['mean_ms']:.2f}")
    _add_macro(macros, "EtoECpuPfiftyMs", f"{lat6['full_end_to_end_fittedq']['p50_ms']:.2f}")
    _add_macro(macros, "EtoECpuPninetyFiveMs", f"{lat6['full_end_to_end_fittedq']['p95_ms']:.2f}")
    _add_macro(macros, "EtoEFeatMs", f"{lat6['feature_extraction_and_norm']['mean_ms']:.2f}")
    _add_macro(macros, "EtoEDualMs", f"{lat6['dual_engine_tcn_plus_lgb']['mean_ms']:.2f}")
    _add_macro(macros, "EtoEScaleMs", f"{lat6['detached_scale_mlp']['mean_ms']:.2f}")
    _add_macro(macros, "EtoEFqCpMs", f"{lat6['fittedq_decision_and_cp']['mean_ms']:.2f}")

    x11 = s6["x11_multifold_xai_25units"]
    g_p = x11["tabular_global_perm_fittedq20"]
    c_p = x11["tabular_within_dataset_cond_perm_fittedq20"]
    s_p = x11["sequence_branch_perm_fittedq20"]
    g_tot = sum(max(v["mean"], 0.0) for v in g_p.values())
    c_tot = sum(max(v["mean"], 0.0) for v in c_p.values())
    s_tot = sum(max(v["mean"], 0.0) for v in s_p.values())
    _add_macro(macros, "XaiGlobTopThreePct", f"{100.0 * (g_p['capacity_fade_slope']['mean'] + g_p['affine_voltage_shape']['mean'] + g_p['ce_and_crate']['mean']) / g_tot:.1f}")
    _add_macro(macros, "XaiCondTopThreePct", f"{100.0 * (c_p['capacity_fade_slope']['mean'] + c_p['affine_voltage_shape']['mean'] + c_p['ce_and_crate']['mean']) / c_tot:.1f}")
    _add_macro(macros, "XaiSeqVoltMean", f"{s_p['affine_voltage_seq']['mean']:.4f}")
    _add_macro(macros, "XaiSeqVoltStd", f"{s_p['affine_voltage_seq']['std']:.4f}")
    _add_macro(macros, "XaiSeqVoltPct", f"{100.0 * s_p['affine_voltage_seq']['mean'] / s_tot:.1f}")

    vw_cv = cv["voi_weights_summary"]
    vw_gr = grp["voi_weights_summary"]
    _add_macro(macros, "WgtSigLCv", f"{vw_cv['sig_L']['mean']:.3f}")
    _add_macro(macros, "WgtSigLCvStd", f"{vw_cv['sig_L']['std']:.3f}")
    _add_macro(macros, "WgtSigLGrp", f"{vw_gr['sig_L']['mean']:.3f}")
    _add_macro(macros, "WgtSigLGrpStd", f"{vw_gr['sig_L']['std']:.3f}")
    _add_macro(macros, "WgtEpistCv", f"{vw_cv['epistemic_disagree']['mean']:.3f}")
    _add_macro(macros, "WgtEpistGrp", f"{vw_gr['epistemic_disagree']['mean']:.3f}")
    _add_macro(macros, "WgtSigSCv", f"{vw_cv['sig_S']['mean']:.3f}")
    _add_macro(macros, "WgtSigSGrp", f"{vw_gr['sig_S']['mean']:.3f}")

    # 6. 100% Post-0C Stage 6 External 6-Dataset & 4-bit LLM Audit (ZERO pre/post-0C mixing!)
    fq_e_w = ext6["fq20_wcp"]
    fq_e_g = ext6["fq20_global_cp"]
    fq_e_p = ext6["fq20_policy_cp"]
    sv38_e = ext6["sv38_wcp"]
    sv32_e = ext6["sv32_wcp"]
    sv90_e = ext6["sv90_wcp"]
    llm_e = ext6["llm_wcp"]
    x12_b = ext6["x12_paired_bootstrap_95ci"]

    _add_macro(macros, "ExtFixedPostTwentyMae", f"{ext_fx_post[20]['logL_mae']:.4f}")
    _add_macro(macros, "ExtFixedPostFiftyMae", f"{ext_fx_post[50]['logL_mae']:.4f}")
    _add_macro(macros, "ExtFixedPostDriftPct", f"{100.0 * (ext_fx_post[50]['logL_mae'] / ext_fx_post[20]['logL_mae'] - 1.0):.1f}")
    _add_macro(macros, "ExtFqCyc", f"{fq_e_w['mean_cycles']:.2f}")
    _add_macro(macros, "ExtFqHr", f"{fq_e_w['mean_hours']:.1f}")
    _add_macro(macros, "ExtFqMae", f"{fq_e_w['logL_mae']:.4f}")
    _add_macro(macros, "ExtFqPolJoint", f"{fq_e_p['joint_picp90_pct']:.2f}")
    _add_macro(macros, "ExtFqGlobJoint", f"{fq_e_g['joint_picp90_pct']:.2f}")
    _add_macro(macros, "ExtFqWcpJointFull", f"{fq_e_w['joint_picp90_pct']:.2f}")
    _add_macro(macros, "ExtFqWcpJointAcc", f"{fq_e_w['joint_picp90_acc_pct']:.2f}")
    _add_macro(macros, "ExtFqWcpLifeFull", f"{fq_e_w['life_picp90_pct']:.2f}")
    _add_macro(macros, "ExtFqWcpLifeAcc", f"{fq_e_w['life_picp90_acc_pct']:.2f}")
    _add_macro(macros, "ExtWcpAbstPct", f"{ext6['wcp_abstention_decomp']['total_abstained_pct']:.2f}")
    _add_macro(macros, "ExtXjtuAbstPct", f"{ext6['wcp_abstention_decomp']['per_lab_abstained_pct']['XJTU']:.2f}")
    _add_macro(macros, "ExtXjtuGlobJoint", f"{fq_e_g['per_lab']['XJTU']['joint_picp90_full_pct']:.1f}")
    _add_macro(macros, "ExtXjtuWcpJointFull", f"{fq_e_w['per_lab']['XJTU']['joint_picp90_full_pct']:.1f}")
    _add_macro(macros, "ExtXjtuWcpJointAcc", f"{fq_e_w['per_lab']['XJTU']['joint_picp90_acc_pct']:.1f}")
    _add_macro(macros, "ExtXjtuWcpLiftFull", f"{fq_e_w['per_lab']['XJTU']['joint_picp90_full_pct'] - fq_e_g['per_lab']['XJTU']['joint_picp90_full_pct']:.1f}")
    _add_macro(macros, "ExtXjtuWcpLiftAcc", f"{fq_e_w['per_lab']['XJTU']['joint_picp90_acc_pct'] - fq_e_g['per_lab']['XJTU']['joint_picp90_full_pct']:.1f}")
    _add_macro(macros, "ExtFqNaMae", f"{fq_e_w['per_lab']['NA-ion']['logL_mae']:.3f}")
    _add_macro(macros, "ExtFqNaLifeCov", f"{fq_e_w['per_lab']['NA-ion']['life_picp90_full_pct']:.1f}")
    _add_macro(macros, "ExtFqNaJointCov", f"{fq_e_w['per_lab']['NA-ion']['joint_picp90_full_pct']:.1f}")
    _add_macro(macros, "ExtFqHneiMae", f"{fq_e_w['per_lab']['HNEI']['logL_mae']:.3f}")
    _add_macro(macros, "ExtFqHneiLifeCov", f"{fq_e_w['per_lab']['HNEI']['life_picp90_full_pct']:.1f}")
    _add_macro(macros, "ExtFqHneiJointCov", f"{fq_e_w['per_lab']['HNEI']['joint_picp90_full_pct']:.1f}")
    _add_macro(macros, "ExtFqCalbMae", f"{fq_e_w['per_lab']['CALB']['logL_mae']:.3f}")
    _add_macro(macros, "ExtFqCalbLifeCov", f"{fq_e_w['per_lab']['CALB']['life_picp90_full_pct']:.1f}")
    _add_macro(macros, "ExtFqMichMae", f"{fq_e_w['per_lab']['MICH']['logL_mae']:.3f}")
    _add_macro(macros, "ExtFqCalceMae", f"{fq_e_w['per_lab']['CALCE']['logL_mae']:.3f}")
    _add_macro(macros, "ExtCalbSensRestored", f"{ext6['calb_0c_sensitivity']['calb_restored_0C_K20_mae']:.4f}")
    _add_macro(macros, "ExtCalbSensZeroed", f"{ext6['calb_0c_sensitivity']['calb_zeroed_0C_K20_mae']:.4f}")

    _add_macro(macros, "ExtSvThirtyEightCyc", f"{sv38_e['mean_cycles']:.2f}")
    _add_macro(macros, "ExtSvThirtyEightMae", f"{sv38_e['logL_mae']:.4f}")
    _add_macro(macros, "ExtSvThirtyTwoCyc", f"{sv32_e['mean_cycles']:.2f}")
    _add_macro(macros, "ExtSvThirtyTwoMae", f"{sv32_e['logL_mae']:.4f}")
    _add_macro(macros, "ExtSvNinetyCyc", f"{sv90_e['mean_cycles']:.2f}")
    _add_macro(macros, "ExtSvNinetyHr", f"{sv90_e['mean_hours']:.1f}")
    _add_macro(macros, "ExtSvNinetyMae", f"{sv90_e['logL_mae']:.4f}")
    _add_macro(macros, "ExtSvNinetyJointFull", f"{sv90_e['joint_picp90_pct']:.2f}")
    _add_macro(macros, "ExtSvNinetyJointAcc", f"{sv90_e['joint_picp90_acc_pct']:.2f}")
    _add_macro(macros, "ExtSvNinetyLifeFull", f"{sv90_e['life_picp90_pct']:.2f}")
    _add_macro(macros, "ExtLlmCyc", f"{llm_e['mean_cycles']:.2f}")
    _add_macro(macros, "ExtLlmHr", f"{llm_e['mean_hours']:.1f}")
    _add_macro(macros, "ExtLlmMae", f"{llm_e['logL_mae']:.4f}")
    _add_macro(macros, "ExtLlmJointFull", f"{llm_e['joint_picp90_pct']:.2f}")
    _add_macro(macros, "ExtLlmJointAcc", f"{llm_e['joint_picp90_acc_pct']:.2f}")
    _add_macro(macros, "ExtLlmLifeFull", f"{llm_e['life_picp90_pct']:.2f}")
    _add_macro(macros, "ExtLlmDeltaCycVsThirtyEight", f"{llm_e['mean_cycles'] - sv38_e['mean_cycles']:+.2f}")
    _add_macro(macros, "ExtLlmVsThirtyEightDiff", f"{x12_b['llm_vs_sv38']['mean_diff']:+.4f}")
    _add_macro(macros, "ExtLlmVsThirtyEightP", f"{x12_b['llm_vs_sv38']['p_value']:.4f}")
    _add_macro(macros, "ExtLlmVsThirtyTwoDiff", f"{x12_b['llm_vs_sv32']['mean_diff']:+.4f}")
    _add_macro(macros, "ExtLlmVsThirtyTwoP", f"{x12_b['llm_vs_sv32']['p_value']:.4f}")
    _add_macro(macros, "ExtLlmVsNinetyDiff", f"{x12_b['llm_vs_sv90_exploratory']['mean_diff']:+.4f}")
    _add_macro(macros, "ExtLlmVsNinetyP", f"{x12_b['llm_vs_sv90_exploratory']['p_value']:.4f}")
    _add_macro(macros, "ExtLlmSaveByNinetyPct", f"{100.0 * (1.0 - sv90_e['mean_cycles'] / llm_e['mean_cycles']):.1f}")

    # Write macros_009.tex
    lines_m = [
        "% AUTO-GENERATED by step_export_macros.py — DO NOT EDIT MANUALLY.",
        "% All macros strictly obey ^[A-Za-z]+$ and map verbatim to Stage 4/5/6 verified JSONs.",
        "",
    ]
    for k, v in macros.items():
        lines_m.append(f"\\newcommand{{\\{k}}}{{{v}}}")
    MACROS_PATH.write_text("\n".join(lines_m) + "\n", encoding="utf-8")

    # =========================================================================
    # TABLE 0: Nomenclature, Notation & Abbreviation Map (Fixes Q01, Q11-Q13, Q18, F14, F18)
    # =========================================================================
    tab0 = r"""\begin{table}[htbp]
\centering
\caption{Summary of mathematical notation, indexing conventions, and standardized method abbreviations.}
\label{tab:nomenclature}
\footnotesize
\setlength{\tabcolsep}{4.5pt}
\begin{tabular}{@{}p{0.23\textwidth}p{0.73\textwidth}@{}}
\toprule
Symbol / Term & Definition \\
\midrule
$\mathcal{T} = \{t_0, \dots, t_{M-1}\}$ & Prespecified checkpoint grid $\{10, 20, 30, 40, 50, 60, 80, 100\}$ cycles (1-based physical cycles; $M = 8$, $T_{\max} = 100$). \\
$k \in \{1, \dots, T_{\max}\},\; k_0$ & Physical 1-based cycle index (stored at 0-based array index $k-1$); $k_0 \in \{1, \dots, 5\}$ is the earliest valid anchor cycle. \\
$L_i,\; y_{L,i},\; y_{S,i,m}$ & Official EOL cycle; natural-log life target $\ln(1 + L_i)$; future capacity retention $100\,Q_{i,t_m+50}/Q_{i,k_0}$ (\%) clipped to $[20, 150]$. \\
$A_{i,m},\; M_{\mathrm{soh},i,m}$ & Alive indicator $\mathbb{I}(t_m < L_i)$; retrospective future-target observability mask $\mathbb{I}(t_m + 50 \le L_i \wedge Q_{i,t_m+50}\text{ finite})$. \\
$V_{\mathrm{aff},k}(u),\; q_{\mathrm{rel},k}$ & Affine-normalized discharge voltage curve on $u \in [0.05, 0.95]$ ($P = 32$) and early-anchored relative capacity $Q_k / Q_{k_0}$. \\
$M_{T,k},\; X_{\mathrm{seq}},\; X_{\mathrm{tab}}$ & Per-cycle temperature validity mask $\in \{0,1\}$; causal sequence tensor ($\mathbb{R}^{100 \times 15}$); tabular prefix vector ($\mathbb{R}^{8 \times 51}$). \\
$z_{\mathrm{tab},i,m}$ & Standardized tabular prefix features transformed by \texttt{SafeStandardizer} fitted exclusively on $\mathcal{I}_{\mathrm{tr}}$. \\
$\hat{\mu}_{L},\; \hat{\mu}_{S},\; \hat{\sigma}_{L},\; \hat{\sigma}_{S}$ & Dual-Engine point forecasts and detached 3-fold inner-OOF heteroscedastic uncertainty scales. \\
$w_{L,i,m},\; w_{S,i,m}$ & Normalized predictive uncertainty scales $\hat{\sigma}_L/\max(\sigma_L,10^{-4})$ and $\hat{\sigma}_S/\max(\sigma_S,1.0)$ (distinct from calibrated $W_{90}$). \\
$s_{i,m} \in \mathbb{R}^7,\; \hat{A}_m^{\mathrm{cont}}$ & Causal 7-D state vector and continuation advantage estimated by ridge regression with nonnegative coefficients ($\beta_m \ge 0$, unrestricted intercept $b_m$). \\
$\mathrm{nAUC}_{[10,60]}$ & Normalized cost--error area $\frac{1}{50}\int_{10}^{60} e_{\mathrm{frontier}}(b)\,db$ in $\ln(1+L)$ MAE units over budgets $[10,60]$ cycles. \\
$\tau_i \le \min(T_{\max}, L_i)$ & Data-dependent stopping horizon (terminating naturally at $\tau_i = L_i$ if $t_m \ge L_i$ occurs before stopping). \\
$S_j^{\sup},\; \hat{q}_{1-\alpha}^{\mathrm{any}},\; \sum w_j$ & Trajectory-supremum nonconformity score, simultaneous grid conformal quantile ($\alpha = 0.10$), and local RBF kernel mass. \\
$W_{90,L},\; \mathrm{Winkler}_{90}$ & Mean 90\% standalone life interval width ($\ln(1+L)$ units) and Winkler interval score ($\alpha = 0.10$, finite intervals). \\
\midrule
\multicolumn{2}{@{}p{0.97\textwidth}@{}}{%
\textit{Standardized abbreviations:} \textbf{Dual-Engine (Fixed-ENS)}: $0.65\,\mathrm{LightGBM} + 0.35\,\mathrm{Causal\text{-}TCN}$ (life) and $0.35/0.65$ (SOH); \textbf{\texttt{FittedQ}}: primary Bellman DP controller; \textbf{\texttt{SimplexVoI}}: 5-channel interpretable comparator; \textbf{CV}: 7-dataset exchangeable cross-validation ($n=778$); \textbf{Group-CV}: 5-dataset protocol-group cross-validation ($n=527$, 234 groups); \textbf{Simult.\ Grid CP}: trajectory-supremum conformal calibration over $\mathcal{T}$; \textbf{Policy-CP}: policy-specific stopped-score conformal calibration; \textbf{RBF-WCP}: empirical RBF-localized weighted conformal heuristic.} \\
\bottomrule
\end{tabular}
\end{table}
"""
    (TABLES_DIR / "tab0_nomenclature.tex").write_text(tab0, encoding="utf-8")

    # =========================================================================
    # TABLE 1: 13 Source Datasets — Verified Provenance, Chemistry, EOL & Voltage (M01-M03, F04-F06, F12)
    # =========================================================================
    cite_keys = {
        "MATR": r"\cite{severson2019natenergy,attia2020closed}",
        "Stanford_2": r"\cite{cui2024stanford}",
        "Tongji": r"\cite{zhu2022natcomm}",
        "HUST": r"\cite{ma2022hust}",
        "SDU": r"\cite{wang2025sdu}",
        "SNL": r"\cite{preger2020snl}",
        "ZN-coin": r"\cite{tan2025batterylife}",
        "NA-ion": r"\cite{tan2025batterylife}",
        "CALB": r"\cite{tan2025batterylife}",
        "XJTU": r"\cite{wang2024xjtu}",
        "MICH": r"\cite{weng2021mich}",
        "CALCE": r"\cite{he2011calce}",
        "HNEI": r"\cite{devie2018hnei}",
    }
    t1_rows = []
    for role, lab_list in [("Internal (7)", cfg.INTERNAL_LABS), ("External (6)", cfg.EXTERNAL_LABS)]:
        for idx_l, lv in enumerate(lab_list):
            p_l = prov[lv]
            m_l = all_labs == lv
            eol_l = all_eol[m_l]
            q_l = all_qnom[m_l]
            x_l = all_xseq[m_l]
            short_l = int(p_l["short_life_le100_count"])
            extrap_l = int(p_l["eol_extrapolated_count"])
            eol_thr = int(p_l["eol_threshold_pct"])
            reb_pct = 100.0 * float(np.mean(np.max(x_l[:, :, 3], axis=1) > 0.01))
            t_rate = 100.0 * float(p_l["mean_temp_valid_rate"])
            t_str = f"{t_rate:.0f}\\%" if t_rate > 0.5 else "0\\%"
            q_lo, q_hi = float(np.min(q_l)), float(np.max(q_l))
            if q_hi < 0.01:
                q_str = f"{q_lo*1e3:.2f}--{q_hi*1e3:.2f}\\,mAh"
            elif abs(q_hi - q_lo) < 0.02:
                q_str = f"{np.median(q_l):.2f}\\,Ah"
            else:
                q_str = f"{q_lo:.2f}--{q_hi:.2f}\\,Ah"
            eol_med = float(np.median(eol_l))
            eol_q25, eol_q75 = np.percentile(eol_l, [25, 75])
            v_str = f"[{float(p_l['v_obs_min_v']):.2f}, {float(p_l['v_obs_max_v']):.2f}]"
            dur_str = f"{float(p_l['median_cyc_dur_hr']):.2f}"
            if role.startswith("Internal"):
                cv_min_c = min(int(((scv[f] == 2) & (int_labs == lv)).sum()) for f in range(scv.shape[0]))
                mlv_el = m_grp_el & (int_labs == lv)
                if mlv_el.any():
                    g_cnt = int(len(np.unique(int_grps[mlv_el])))
                    g_min_c = min(int(((sgr[f] == 2) & (int_labs == lv)).sum()) for f in range(sgr.shape[0]))
                    split_s = f"{cv_min_c} / {g_cnt} ({g_min_c})"
                else:
                    split_s = f"{cv_min_c} / Excl."
            else:
                split_s = "Held-out"
            role_txt = role if idx_l == 0 else ""
            raw_c, kept_c = int(p_l["raw_pkl_count"]), int(p_l["kept_count"])
            chem_disp = p_l["chemistry"].replace("+", "$+$")
            t1_rows.append(
                f"{role_txt} & \\texttt{{{_esc(lv)}}}{cite_keys[lv]} & {chem_disp} & {raw_c}$\\to${kept_c} & {q_str} & "
                f"{v_str} & {eol_med:.0f} [{eol_q25:.0f}--{eol_q75:.0f}] & {eol_thr}\\% ({extrap_l}) & {short_l} & "
                f"{dur_str} & {t_str} & {split_s} \\\\"
            )
        if role.startswith("Internal"):
            t1_rows.append(r"\midrule")

    tab1 = (
        r"""\begin{table}[htbp]
\centering
\caption{Verified provenance of the 13 source datasets (\RawPklCells\ raw cell files $\to$ \TotalCells\ labeled cells; \DroppedNoLabel\ omitted solely for missing official life labels in \texttt{BatteryLife} processed archives~\cite{tan2025batterylife}; 0 dropped after label check). EOL threshold (\%) and number of extrapolated labels ($L_i > N_{\mathrm{recorded},i}$) are listed explicitly; all \ShortLifeCells\ short-lived cells ($L_i \le 100$) are measured within recorded cycles. Voltage intervals summarize metadata limits with dataset defaults for missing specifications; cycle duration reports median per-cycle hours.}
\label{tab:datasets}
\resizebox{\textwidth}{!}{%
\begin{tabular}{@{}lllcccrccrcc@{}}
\toprule
Cohort & Dataset & Chemistry (Cathode / Anode) & Raw$\to$Kept & Nominal Cap. & Limit $V$ (V) & Median EOL [Q1--Q3], cyc & EOL Thr.\ (Extrap.) & $L{\le}100$ & Med.\ Dur.\ (h) & Temp.\ & CV / Grp $G$ ($\min n_{\mathrm{cal}}$) \\
\midrule
"""
        + "\n".join(t1_rows)
        + "\n\\midrule\n"
        + f"\\textbf{{Total}} & \\textbf{{13 Datasets}} & \\textbf{{Li$^+$ / Zn$^{{2+}}$ / Na$^+$}} & \\textbf{{{int(s5['total_raw_pkls_across_13_datasets']):,}$\\to${n_total}}} & "
        + f"\\textbf{{$\\sim${cap_ratio/1e5:.2f}$\\times 10^5\\times$}} & — & — & \\textbf{{({extrap_int + extrap_ext} extrap.)}} & \\textbf{{{n_short_100}}} & — & — & $\\ge 10$ / \\textbf{{{n_grp_groups}}} ($\\ge 10$) \\\\\n"
        + r"""\bottomrule
\end{tabular}%
}
\end{table}
"""
    )
    (TABLES_DIR / "tab1_datasets.tex").write_text(tab1, encoding="utf-8")

    # =========================================================================
    # TABLE 2: Standalone Normalized Pareto Cost-Error nAUC[10,60] w/ Raw & 7-Family Holm NB p (X08, F11)
    # =========================================================================
    auc_order = [
        ("active_ens_fittedq", "ActiveBatt (FittedQ)", "Active Dual-Engine (Primary)", None),
        ("active_ens", "ActiveBatt (SimplexVoI)", "Active Dual-Engine (Comparator)", None),
        ("heuristic_ens", "Heuristic-Width", "Active Single-Signal", None),
        ("active_lgb", "Active-LGB", "Active Single-Engine", None),
        ("active_xgb", "Active-XGB", "Active Single-Engine", None),
        ("fixed_ens", "Fixed Dual-Engine (ENS)", "Fixed Dual-Engine", "ens"),
        ("fixed_lgb", "Fixed LightGBM", "Fixed GBDT", "lgb"),
        ("fixed_xgb", "Fixed XGBoost", "Fixed GBDT", "xgb"),
        ("fixed_resmlp", "Fixed ResMLP", "Fixed Tabular Deep", "resmlp"),
        ("fixed_tcn", "Fixed Causal-TCN", "Fixed Sequence Deep", "tcn"),
        ("fixed_xlstm", "Fixed Causal-xLSTM", "Fixed Sequence Deep", "xlstm"),
        ("fixed_gru", "Fixed Causal-GRU", "Fixed Sequence Deep", "gru"),
    ]
    cv_auc_min = min(cv["pareto_auc_10_60"][k]["mean"] for k, _, _, _ in auc_order)
    gr_auc_min = min(grp["pareto_auc_10_60"][k]["mean"] for k, _, _, _ in auc_order)
    t2_rows = []
    for key, label, fam, eng_short in auc_order:
        cm, cs = cv["pareto_auc_10_60"][key]["mean"], cv["pareto_auc_10_60"][key]["std"]
        gm, gs = grp["pareto_auc_10_60"][key]["mean"], grp["pareto_auc_10_60"][key]["std"]
        c_str = f"\\textbf{{{cm:.5f} $\\pm$ {cs:.5f}}}" if abs(cm - cv_auc_min) < 1e-12 else f"{cm:.5f} $\\pm$ {cs:.5f}"
        g_str = f"\\textbf{{{gm:.5f} $\\pm$ {gs:.5f}}}" if abs(gm - gr_auc_min) < 1e-12 else f"{gm:.5f} $\\pm$ {gs:.5f}"
        if key == "active_ens_fittedq":
            pcv_s, pgr_s = "ref", "ref"
        elif eng_short is not None:
            r_c = s6["x08_nauc_holm_7family"]["cv_7lab"]["raw"][eng_short]
            h_c = s6["x08_nauc_holm_7family"]["cv_7lab"]["holm_7family"][eng_short]
            r_g = s6["x08_nauc_holm_7family"]["group_5lab"]["raw"][eng_short]
            h_g = s6["x08_nauc_holm_7family"]["group_5lab"]["holm_7family"][eng_short]
            pcv_s = f"{r_c:.4f} / {h_c:.4f}"
            pgr_s = f"{r_g:.4f} / {h_g:.4f}"
        else:
            pcv_s, pgr_s = "—", "—"
        lf = f"\\textbf{{{label}}}" if key == "active_ens_fittedq" else label
        t2_rows.append(f"{lf} & {fam} & {c_str} & {g_str} & {pcv_s} & {pgr_s} \\\\")

    tab2 = (
        r"""\begin{table}[htbp]
\centering
\caption{Normalized cost--error area $\mathrm{nAUC}_{[10,60]} = \frac{1}{50}\int_{10}^{60} e_{\mathrm{frontier}}(b)\,db$ ($\ln(1+L)$ MAE units; mean $\pm$ SD across the 5 folds, evaluated on each fold's 5-seed-averaged curve). Fold-level Nadeau--Bengio corrected paired $t$-tests ($\mathrm{df}=4$) compare \texttt{FittedQ} against the seven fixed engines, reporting both nominal ($p_{\mathrm{raw}}$) and 7-family Holm-adjusted ($p_{\mathrm{holm}}$) values. Although \texttt{FittedQ} attains the lowest mean $\mathrm{nAUC}_{[10,60]}$ in both regimes, none of the seven fixed-engine AUC contrasts reaches $p_{\mathrm{holm}} < 0.05$ at $\mathrm{df}=4$.}
\label{tab:pareto_nauc}
\resizebox{\textwidth}{!}{%
\begin{tabular}{@{}llcccc@{}}
\toprule
Method / Policy & Family & CV $\mathrm{nAUC}_{[10,60]}$ ($\downarrow$) & Group-CV $\mathrm{nAUC}_{[10,60]}$ ($\downarrow$) & CV NB $p_{\mathrm{raw}} / p_{\mathrm{holm}}$ & Group NB $p_{\mathrm{raw}} / p_{\mathrm{holm}}$ \\
\midrule
"""
        + "\n".join(t2_rows)
        + r"""
\bottomrule
\end{tabular}%
}
\end{table}
"""
    )
    (TABLES_DIR / "tab2_pareto_nauc.tex").write_text(tab2, encoding="utf-8")

    # =========================================================================
    # TABLE 3: Confirmatory Dev-Frozen FittedQ (X03/X06/X10) & Seven-Engine Parity (F02/F03/F11)
    # =========================================================================
    def _ci_str(blk: dict) -> str:
        return f"{blk['mean_diff']:+.4f} [{blk['ci95_lo']:+.4f}, {blk['ci95_hi']:+.4f}] ($p={blk['p_value']:.4f}$)"

    t3a_rows = [
        f"CV & \\textbf{{Frozen \\texttt{{FittedQ}} ($\\le 20$c)}} & {cv_fq20_a['mean_cycles']:.2f} ({s6_cv['x03_frozen_dev_budget_audit']['fittedq_cap20']['dev_oof_mean_cycles']:.2f}) & {cv_fq20_a['mean_hours']:.1f} & \\textbf{{{cv_fq20_a['logL_mae']:.4f}}} & \\textbf{{{cv_fq20_a['pred_only_logL_mae']:.4f}}} & {cv_fq20_a['nat_eol_pct']:.2f}\\% & {s6_cv['x06_common_horizon_soh']['fq20_soh_mae_on_common']:.3f} & {_ci_str(cv_b['fq20_frozen_vs_fixed_ens_K20'])} \\\\",
        f"CV & Fixed-ENS ($K{{=}}20$) & {cv_fk20_d['mean_cycles']:.2f} & {cv_hr['fixed_ens_K20_mean_hours']:.1f} & {cv_fk20_d['logL_mae']:.4f} & {cv_fk20_d['pred_only_logL_mae']:.4f} & {cv_fk20_d['nat_eol_pct']:.2f}\\% & {s6_cv['x06_common_horizon_soh']['fixedK20_soh_mae_on_common']:.3f} & ref (equal-MAE sav.: $-{cv_hr['equal_mae_cycle_savings_vs_ens_pct']:.1f}\\%$ cyc / $-{cv_hr['equal_mae_hour_savings_vs_ens_pct']:.1f}\\%$ h) \\\\",
        f"CV & Matched-Random Stop & {s6_cv['x09_state_and_random_ablations']['matched_dist_random_stop']['frozen20_cycles']:.2f} & — & {s6_cv['x09_state_and_random_ablations']['matched_dist_random_stop']['frozen20_mae']:.4f} & — & — & — & vs \\texttt{{FittedQ}}: {_ci_str(cv_b['fq20_frozen_vs_matched_random_stop'])} \\\\",
        f"CV & Frozen \\texttt{{FittedQ}} ($\\le 30$c) & {cv_fq30_a['mean_cycles']:.2f} ({s6_cv['x03_frozen_dev_budget_audit']['fittedq_cap30']['dev_oof_mean_cycles']:.2f}) & {cv_fq30_a['mean_hours']:.1f} & {cv_fq30_a['logL_mae']:.4f} & {cv_fq30_a['pred_only_logL_mae']:.4f} & {cv_fq30_a['nat_eol_pct']:.2f}\\% & {cv_fq30_a['soh_mae_pp']:.3f} & vs $K{{=}}30$: {_ci_str(cv_b['fq30_frozen_vs_fixed_ens_K30'])} \\\\",
        r"\midrule",
        f"Group & \\textbf{{Frozen \\texttt{{FittedQ}} ($\\le 20$c)}} & {gr_fq20_a['mean_cycles']:.2f} ({s6_gr['x03_frozen_dev_budget_audit']['fittedq_cap20']['dev_oof_mean_cycles']:.2f}) & {gr_fq20_a['mean_hours']:.1f} & \\textbf{{{gr_fq20_a['logL_mae']:.4f}}} & \\textbf{{{gr_fq20_a['pred_only_logL_mae']:.4f}}} & {gr_fq20_a['nat_eol_pct']:.2f}\\% & {s6_gr['x06_common_horizon_soh']['fq20_soh_mae_on_common']:.3f} & {_ci_str(gr_b['fq20_frozen_vs_fixed_ens_K20'])} \\\\",
        f"Group & Fixed-ENS ($K{{=}}20$) & {gr_fk20_d['mean_cycles']:.2f} & {gr_hr['fixed_ens_K20_mean_hours']:.1f} & {gr_fk20_d['logL_mae']:.4f} & {gr_fk20_d['pred_only_logL_mae']:.4f} & {gr_fk20_d['nat_eol_pct']:.2f}\\% & {s6_gr['x06_common_horizon_soh']['fixedK20_soh_mae_on_common']:.3f} & ref (equal-MAE sav.: $-{gr_hr['equal_mae_cycle_savings_vs_ens_pct']:.1f}\\%$ cyc / $-{gr_hr['equal_mae_hour_savings_vs_ens_pct']:.1f}\\%$ h) \\\\",
        f"Group & Matched-Random Stop & {s6_gr['x09_state_and_random_ablations']['matched_dist_random_stop']['frozen20_cycles']:.2f} & — & {s6_gr['x09_state_and_random_ablations']['matched_dist_random_stop']['frozen20_mae']:.4f} & — & — & — & vs \\texttt{{FittedQ}}: {_ci_str(gr_b['fq20_frozen_vs_matched_random_stop'])} \\\\",
        f"Group & Frozen \\texttt{{FittedQ}} ($\\le 30$c) & {gr_fq30_a['mean_cycles']:.2f} ({s6_gr['x03_frozen_dev_budget_audit']['fittedq_cap30']['dev_oof_mean_cycles']:.2f}) & {gr_fq30_a['mean_hours']:.1f} & {gr_fq30_a['logL_mae']:.4f} & {gr_fq30_a['pred_only_logL_mae']:.4f} & {gr_fq30_a['nat_eol_pct']:.2f}\\% & {gr_fq30_a['soh_mae_pp']:.3f} & vs $K{{=}}30$: {_ci_str(gr_b['fq30_frozen_vs_fixed_ens_K30'])} \\\\",
    ]

    # Panel B: Seven-Engine Fixed K=20 Benchmark Parity (F02, F03, Q03, N06/N07!)
    eng_b_rows = [
        ("ens", "Fixed Dual-Engine"),
        ("lgb", "Fixed LightGBM"),
        ("xgb", "Fixed XGBoost"),
        ("resmlp", "Fixed ResMLP"),
        ("tcn", "Fixed Causal-TCN"),
        ("xlstm", "Fixed Causal-xLSTM"),
        ("gru", "Fixed Causal-GRU"),
    ]
    t3b_rows = []
    for e, lbl in eng_b_rows:
        dc = cv["fixed_baselines"][e]["20"]
        dg = grp["fixed_baselines"][e]["20"]
        k20 = f"vs_fixed_{e}_K20"
        ph_c = cv20["fittedq_bootstrap_p_holm"][k20]
        ph_g = gr20["fittedq_bootstrap_p_holm"][k20]
        csav, ckeq = cv20[f"vs_fixed_{e}"]["cycle_savings_pct"], cv20[f"vs_fixed_{e}"]["fixed_cycles_for_equal_mae"]
        gsav, gkeq = gr20[f"vs_fixed_{e}"]["cycle_savings_pct"], gr20[f"vs_fixed_{e}"]["fixed_cycles_for_equal_mae"]
        t3b_rows.append(
            f"{lbl} & {dc['logL_mae']:.4f} & {dc['rul_mape_pct']:.1f}\\% & {dc['soh_mae_pp']:.3f} & {ph_c:.4f} & $-{csav:.1f}\\%$ ({ckeq:.1f}) & "
            f"{dg['logL_mae']:.4f} & {dg['rul_mape_pct']:.1f}\\% & {dg['soh_mae_pp']:.3f} & {ph_g:.4f} & $-{gsav:.1f}\\%$ ({gkeq:.1f}) \\\\"
        )

    tab3 = (
        r"""\begin{table}[htbp]
\centering
\caption{Early-budget performance and seven-engine comparison. \textbf{Panel~A (Confirmatory Dev-Frozen Operating Points):} Penalty $\lambda_{\mathrm{cost}}$ is selected strictly on inner $\mathcal{I}_{\mathrm{dev}}$ OOF predictions ($\bar{\tau}_{\mathrm{dev}} \le 20$ or $30$ cycles, shown in parentheses) and applied unchanged to outer test folds (zero test-set selection); predictive-only MAE excludes natural-EOL stops ($NATCV\%$ CV, $NATGR\%$ Group-CV), and SOH MAE is evaluated on the common observable cell set ($n = NCVOBS$/fold CV, $NGROBS$/fold Group-CV). Paired 95\% bootstrap CIs and two-sided $p$-values use $B = 10{,}000$ cell (CV) or 234-cluster (Group-CV) resamples. \textbf{Panel~B (Seven Fixed-$K{=}20$ Engines):} Dual-target accuracy (life-normalized absolute RUL error and future SOH MAE), Holm-adjusted $p$-values of sweep \texttt{FittedQ} ($\le 20$ cycles) vs.\ each fixed engine, and \texttt{SimplexVoI} equal-MAE cycle-proxy savings ($K_{\mathrm{eq}}$ in cycles).}
\label{tab:early_budget}
\resizebox{\textwidth}{!}{%
\begin{tabular}{@{}llccccccl@{}}
\toprule
\multicolumn{9}{@{}l}{\textbf{Panel A: Confirmatory Dev-Frozen \texttt{FittedQ} vs.\ Fixed-ENS and Matched-Random Stopping (Zero Outer-Test Contact)}} \\
\midrule
Regime & Method & Test $\bar{\tau}$ (Dev), cyc & Mean Hours & All-Cell MAE & Pred.-Only MAE & Nat.-EOL & Common SOH (pp) & Paired $\Delta\ln(1+L)$ MAE [95\% CI] ($p$) \\
\midrule
"""
        + "\n".join(t3a_rows)
        + r"""
\bottomrule
\end{tabular}%
}

\vspace{0.55em}
\resizebox{\textwidth}{!}{%
\begin{tabular}{@{}lccccc|ccccc@{}}
\toprule
\multicolumn{11}{@{}l}{\textbf{Panel B: Seven Fixed-$K{=}20$ Engines — Dual-Target Parity, Sweep \texttt{FittedQ} Holm $p$, and \texttt{SimplexVoI} Equal-MAE Cycle Proxy}} \\
\midrule
& \multicolumn{5}{c|}{7-Dataset Exchangeable CV ($n{=}778$)} & \multicolumn{5}{c}{5-Dataset Protocol-Group CV ($n{=}527$, 234 groups)} \\
\cmidrule(lr){2-6}\cmidrule(lr){7-11}
Fixed Engine ($K{=}20$) & $\ln(1{+}L)$ MAE & RUL Err.\ (\%) & SOH (pp) & \texttt{FittedQ} $p_{\mathrm{holm}}$ & \texttt{Simplex} Sav.\ ($K_{\mathrm{eq}}$) & $\ln(1{+}L)$ MAE & RUL Err.\ (\%) & SOH (pp) & \texttt{FittedQ} $p_{\mathrm{holm}}$ & \texttt{Simplex} Sav.\ ($K_{\mathrm{eq}}$) \\
\midrule
"""
        + "\n".join(t3b_rows)
        + r"""
\bottomrule
\end{tabular}%
}
\end{table}
"""
    )
    tab3 = (tab3.replace("NATCV", f"{cv_fq20_a['nat_eol_pct']:.2f}")
                .replace("NATGR", f"{gr_fq20_a['nat_eol_pct']:.2f}")
                .replace("NCVOBS", f"{s6_cv['x06_common_horizon_soh']['n_common_cells']:.1f}")
                .replace("NGROBS", f"{s6_gr['x06_common_horizon_soh']['n_common_cells']:.1f}"))
    (TABLES_DIR / "tab3_early_budget.tex").write_text(tab3, encoding="utf-8")

    # =========================================================================
    # TABLE 4: Conformal Calibration Suite UNIFIED ON PRIMARY Dev-Frozen FittedQ (M13, M14, M27, X04/X05)
    # =========================================================================
    cal_rows = []
    for reg_lbl, reg_blk, fk_blk, nb_blk in [
        ("CV", s6_cv["x04_x05_fittedq_frozen20_calibrators"], cv_fk20_d, s6_cv["x05_width_nb_tests_fittedq20"]),
        ("Group", s6_gr["x04_x05_fittedq_frozen20_calibrators"], gr_fk20_d, s6_gr["x05_width_nb_tests_fittedq20"]),
    ]:
        if reg_lbl == "Group":
            cal_rows.append(r"\midrule")
        items = [
            ("MarginalSplitCP (per-cp)", reg_blk["marginal_cp"], False),
            ("Policy-Specific Stopped-Score CP", reg_blk["policy_specific_cp"], False),
            ("Simultaneous Grid CP (Thm.\\ 2)", reg_blk["anytime_valid_cp"], True),
            ("Mondrian-Grid CP (per dataset)", reg_blk["mondrian_anytime"], False),
            ("Bonferroni 8-cp ($\\alpha/8$)", reg_blk["bonferroni_8cp"], False),
            ("Dedicated Fixed-$K{=}20$ CP (Fixed-ENS)", fk_blk, False),
        ]
        for cname, d, is_hi in items:
            lf = f"\\textbf{{{cname}}}" if is_hi else cname
            note_s = "—"
            if "Simultaneous" in cname:
                comp = 100.0 * (1.0 - d["w90_life_logL"] / reg_blk["bonferroni_8cp"]["w90_life_logL"])
                note_s = f"$-{comp:.1f}\\%$ vs Bonf ($p={nb_blk['bonferroni_minus_anytime']['p_value']:.4f}$)"
            elif "Policy-Specific" in cname:
                note_s = f"Sim.-Pol.\\ tax $+{nb_blk['anytime_minus_policy_specific']['mean_diff']:.2f}$ ($p={nb_blk['anytime_minus_policy_specific']['p_value']:.4f}$)"
            elif "Dedicated" in cname:
                pct_nar = 100.0 * (1.0 - reg_blk["policy_specific_cp"]["w90_life_logL"] / d["w90_life_logL"])
                note_s = f"Policy-CP $-{pct_nar:.1f}\\%$ narrower"
            cal_rows.append(
                f"{reg_lbl} & {lf} & {d['mean_cycles']:.2f} & {d['joint_picp90_pct']:.2f}\\% & {d['pred_only_joint_picp90_pct']:.2f}\\% & "
                f"{d['life_picp90_pct']:.2f}\\% & {d['worst_lab_picp90_pct']:.2f}\\% & {d['w90_life_logL']:.4f} & {d['winkler90_life']:.4f} & {note_s} \\\\"
            )

    tab4 = (
        r"""\begin{table}[htbp]
\centering
\caption{Conformal calibration comparison unified on the primary dev-frozen \texttt{FittedQ} controller ($\bar{\tau} \le 20$ cycles; $0.00\%$ infinite-interval rate across all internal runs) alongside \texttt{Dedicated Fixed-$K{=}20$ CP} on Fixed-ENS. Columns distinguish all-cell vs.\ predictive-only joint coverage (excluding natural-EOL stops), standalone life coverage, fold-minimum dataset joint coverage (mean across 25 runs), standalone life interval width $W_{90,L}$ ($\ln(1+L)$ units), and $\mathrm{Winkler}_{90}$. Width contrasts report Nadeau--Bengio paired $t$-test $p$-values ($\mathrm{df}=4$).}
\label{tab:conformal_fittedq}
\resizebox{\textwidth}{!}{%
\begin{tabular}{@{}llcccccccl@{}}
\toprule
Regime & Calibrator (on Frozen \texttt{FittedQ}, except last row) & $\bar{\tau}$ (cyc) & Joint Cov.\ (\%) & Pred.-Only Joint & Life Cov.\ (\%) & Fold-Min Dataset & $W_{90,L}$ ($\ln$) & $\mathrm{Winkler}_{90}$ & Width Contrast (NB $\mathrm{df}{=}4$) \\
\midrule
"""
        + "\n".join(cal_rows)
        + r"""
\bottomrule
\end{tabular}%
}
\end{table}
"""
    )
    (TABLES_DIR / "tab4_conformal_fittedq.tex").write_text(tab4, encoding="utf-8")

    # =========================================================================
    # TABLE 5: Component Ablations, Channel-Hours, Full E2E Latency & 25-Run Multi-Fold XAI (X09/X10/X11)
    # =========================================================================
    st_cv = s6_cv["x09_state_and_random_ablations"]
    st_gr = s6_gr["x09_state_and_random_ablations"]
    fu_cv = s6_cv["x09_fusion_weight_sensitivity"]
    fu_gr = s6_gr["x09_fusion_weight_sensitivity"]

    t5a_rows = [
        f"\\texttt{{FittedQ}} Full 7-D state & {st_cv['full_7d']['nAUC_10_60']:.5f} & {st_cv['full_7d']['frozen20_mae']:.4f} ({st_cv['full_7d']['frozen20_cycles']:.1f}c) & {st_gr['full_7d']['nAUC_10_60']:.5f} & {st_gr['full_7d']['frozen20_mae']:.4f} ({st_gr['full_7d']['frozen20_cycles']:.1f}c) \\\\",
        f"\\quad w/o $\\Delta w_m^+$ (6-D) & {st_cv['no_dw_6d']['nAUC_10_60']:.5f} & {st_cv['no_dw_6d']['frozen20_mae']:.4f} ({st_cv['no_dw_6d']['frozen20_cycles']:.1f}c) & {st_gr['no_dw_6d']['nAUC_10_60']:.5f} & {st_gr['no_dw_6d']['frozen20_mae']:.4f} ({st_gr['no_dw_6d']['frozen20_cycles']:.1f}c) \\\\",
        f"\\quad w/o $d_{{\\mathrm{{OOD}}}}$ (6-D) & {st_cv['no_ood_6d']['nAUC_10_60']:.5f} & {st_cv['no_ood_6d']['frozen20_mae']:.4f} ({st_cv['no_ood_6d']['frozen20_cycles']:.1f}c) & {st_gr['no_ood_6d']['nAUC_10_60']:.5f} & {st_gr['no_ood_6d']['frozen20_mae']:.4f} ({st_gr['no_ood_6d']['frozen20_cycles']:.1f}c) \\\\",
        f"\\quad w/o both $\\Delta w_m^+$ \\& $d_{{\\mathrm{{OOD}}}}$ (5-D) & {st_cv['no_dw_no_ood_5d']['nAUC_10_60']:.5f} & {st_cv['no_dw_no_ood_5d']['frozen20_mae']:.4f} ({st_cv['no_dw_no_ood_5d']['frozen20_cycles']:.1f}c) & {st_gr['no_dw_no_ood_5d']['nAUC_10_60']:.5f} & {st_gr['no_dw_no_ood_5d']['frozen20_mae']:.4f} ({st_gr['no_dw_no_ood_5d']['frozen20_cycles']:.1f}c) \\\\",
        r"\midrule",
        f"Fusion: Dual-Engine 65/35 (proposed) & \\textbf{{{fu_cv['dual_65_35']['nAUC_10_60']:.5f}}} & \\textbf{{{fu_cv['dual_65_35']['K20_logL_mae']:.4f}}} ($K{{=}}20$) & \\textbf{{{fu_gr['dual_65_35']['nAUC_10_60']:.5f}}} & \\textbf{{{fu_gr['dual_65_35']['K20_logL_mae']:.4f}}} ($K{{=}}20$) \\\\",
        f"Fusion: Balanced 50/50 & {fu_cv['balanced_50_50']['nAUC_10_60']:.5f} & {fu_cv['balanced_50_50']['K20_logL_mae']:.4f} ($K{{=}}20$) & {fu_gr['balanced_50_50']['nAUC_10_60']:.5f} & {fu_gr['balanced_50_50']['K20_logL_mae']:.4f} ($K{{=}}20$) \\\\",
        f"Fusion: LightGBM only (100/0) & {fu_cv['lgb_only_100_0']['nAUC_10_60']:.5f} & {fu_cv['lgb_only_100_0']['K20_logL_mae']:.4f} ($K{{=}}20$) & {fu_gr['lgb_only_100_0']['nAUC_10_60']:.5f} & {fu_gr['lgb_only_100_0']['K20_logL_mae']:.4f} ($K{{=}}20$) \\\\",
        f"Fusion: Causal-TCN only (0/100) & {fu_cv['tcn_only_0_100']['nAUC_10_60']:.5f} & {fu_cv['tcn_only_0_100']['K20_logL_mae']:.4f} ($K{{=}}20$) & {fu_gr['tcn_only_0_100']['nAUC_10_60']:.5f} & {fu_gr['tcn_only_0_100']['K20_logL_mae']:.4f} ($K{{=}}20$) \\\\",
        r"\midrule",
        f"Prop.\\ 1 Invariant vs.\\ Raw ($K{{=}}20$) & \\multicolumn{{2}}{{c}}{{CV: \\textbf{{{p1_ab['prop1_invariant']['cv_K20_logL_mae']:.4f}}} vs.\\ {p1_ab['raw_dimensional']['cv_K20_logL_mae']:.4f}}} & \\multicolumn{{2}}{{c}}{{Ext.\\ 6-Dataset: \\textbf{{{p1_ab['prop1_invariant']['ext_6lab_K20_logL_mae']:.4f}}} vs.\\ {p1_ab['raw_dimensional']['ext_6lab_K20_logL_mae']:.4f} (\\texttt{{NA-ion}}: \\textbf{{{p1_ab['prop1_invariant']['ext_NAion_K20_logL_mae']:.4f}}} vs.\\ {p1_ab['raw_dimensional']['ext_NAion_K20_logL_mae']:.4f})}} \\\\",
    ]

    # Panel B: Channel-Hours, Full E2E Latency Breakdown & 25-Run XAI
    cv_q = cv_hr["fq20_p50_p90_p95_hours"]
    cv_eq = cv_hr["fixed_ens_K20_p50_p90_p95_hours"]
    gr_q = gr_hr["fq20_p50_p90_p95_hours"]
    gr_eq = gr_hr["fixed_ens_K20_p50_p90_p95_hours"]
    t5b_rows = [
        f"Channel-Hours (CV) & \\texttt{{FittedQ}}: {cv_hr['fq20_mean_hours']:.1f}\\,h (P50 {cv_q[0]:.1f}, P90 {cv_q[1]:.1f}, P95 {cv_q[2]:.1f}) & Fixed-ENS $K{{=}}20$: {cv_hr['fixed_ens_K20_mean_hours']:.1f}\\,h (P50 {cv_eq[0]:.1f}, P95 {cv_eq[2]:.1f}); $-{cv_hr['equal_mae_hour_savings_vs_ens_pct']:.1f}\\%$ equal-MAE h \\\\",
        f"Channel-Hours (Group) & \\texttt{{FittedQ}}: {gr_hr['fq20_mean_hours']:.1f}\\,h (P50 {gr_q[0]:.1f}, P90 {gr_q[1]:.1f}, P95 {gr_q[2]:.1f}) & Fixed-ENS $K{{=}}20$: {gr_hr['fixed_ens_K20_mean_hours']:.1f}\\,h (P50 {gr_eq[0]:.1f}, P95 {gr_eq[2]:.1f}); $-{gr_hr['equal_mae_hour_savings_vs_ens_pct']:.1f}\\%$ equal-MAE h \\\\",
        f"Full E2E CPU Latency & \\textbf{{{lat6['full_end_to_end_fittedq']['mean_ms']:.2f}\\,ms/cell}} (P50 {lat6['full_end_to_end_fittedq']['p50_ms']:.2f}, P95 {lat6['full_end_to_end_fittedq']['p95_ms']:.2f}\\,ms) & Feat./Norm {lat6['feature_extraction_and_norm']['mean_ms']:.2f} + Dual-Engine {lat6['dual_engine_tcn_plus_lgb']['mean_ms']:.2f} + Scale {lat6['detached_scale_mlp']['mean_ms']:.2f} + \\texttt{{FittedQ}}/CP {lat6['fittedq_decision_and_cp']['mean_ms']:.2f}\\,ms \\\\",
        f"25-Run Tabular XAI & Global Top-3: \\textbf{{{100.0*(g_p['capacity_fade_slope']['mean']+g_p['affine_voltage_shape']['mean']+g_p['ce_and_crate']['mean'])/g_tot:.1f}\\%}} (Fade {g_p['capacity_fade_slope']['mean']:.3f}$\\pm${g_p['capacity_fade_slope']['std']:.3f}) & Within-Dataset Cond.\\ Top-3: \\textbf{{{100.0*(c_p['capacity_fade_slope']['mean']+c_p['affine_voltage_shape']['mean']+c_p['ce_and_crate']['mean'])/c_tot:.1f}\\%}} (Fade {c_p['capacity_fade_slope']['mean']:.3f}, Volt {c_p['affine_voltage_shape']['mean']:.3f}) \\\\",
        f"25-Run Sequence XAI & Causal-TCN Affine Voltage: \\textbf{{+{s_p['affine_voltage_seq']['mean']:.3f}$\\pm${s_p['affine_voltage_seq']['std']:.3f}}} ({100.0*s_p['affine_voltage_seq']['mean']/s_tot:.1f}\\%) & Capacity Dyn.\\ +{s_p['capacity_dynamics_seq']['mean']:.3f}, CE/C-rate +{s_p['ce_and_crate_seq']['mean']:.3f}, Temp Mask +{s_p['temp_masked_seq']['mean']:.3f} \\\\",
    ]

    tab5 = (
        r"""\begin{table}[htbp]
\centering
\caption{Targeted component ablations, real timestamp channel-hour accounting, full end-to-end \texttt{FittedQ} CPU latency (20 warm-up + 200 timed single-cell runs across all 8 checkpoints; Intel 32-core host, PyTorch single-threaded, LightGBM default \texttt{n\_jobs=6}), and 25-run multi-fold grouped permutation importance.}
\label{tab:ablations_timing}
\resizebox{\textwidth}{!}{%
\begin{tabular}{@{}lcccc@{}}
\toprule
\multicolumn{5}{@{}l}{\textbf{Panel A: Controller State Ablation, Dual-Engine Fusion Sensitivity, and Proposition~1 Representation Ablation}} \\
\midrule
Configuration & CV $\mathrm{nAUC}_{[10,60]}$ & CV Frozen $\le 20$c / $K{=}20$ MAE & Group $\mathrm{nAUC}_{[10,60]}$ & Group Frozen $\le 20$c / $K{=}20$ MAE \\
\midrule
"""
        + "\n".join(t5a_rows)
        + r"""
\bottomrule
\end{tabular}%
}

\vspace{0.55em}
\resizebox{\textwidth}{!}{%
\begin{tabular}{@{}lll@{}}
\toprule
\multicolumn{3}{@{}l}{\textbf{Panel B: Real Timestamp Channel-Hours, End-to-End CPU Latency, and 25-Run Multi-Fold Feature Attribution}} \\
\midrule
Audit Dimension & Primary Metric & Component Breakdown / Sensitivity Detail \\
\midrule
"""
        + "\n".join(t5b_rows)
        + r"""
\bottomrule
\end{tabular}%
}
\end{table}
"""
    )
    (TABLES_DIR / "tab5_ablations_and_timing.tex").write_text(tab5, encoding="utf-8")

    # =========================================================================
    # TABLE 6: 100% Post-0C External 6-Dataset Transfer & 4-bit LLM Audit (X04/X07/X12, M11/M12)
    # =========================================================================
    t6a_rows = []
    for lv in cfg.EXTERNAL_LABS:
        p_l = prov[lv]
        dw = fq_e_w["per_lab"][lv]
        dg = fq_e_g["per_lab"][lv]
        chem_s = p_l["chemistry"].replace("+", "$+$")
        t6a_rows.append(
            f"\\texttt{{{_esc(lv)}}} & {chem_s} ({int(p_l['eol_threshold_pct'])}\\%) & {int(p_l['kept_count'])} & "
            f"{dw['mean_cycles']:.1f} & {dw['mean_hours']:.1f} & {dw['logL_mae']:.3f} & {dg['joint_picp90_full_pct']:.1f}\\% & "
            f"{dw['joint_picp90_full_pct']:.1f}\\% / {dw['joint_picp90_acc_pct']:.1f}\\% & {dw['life_picp90_full_pct']:.1f}\\% / {dw['life_picp90_acc_pct']:.1f}\\% & {dw['abstention_pct']:.1f}\\% \\\\"
        )

    t6b_rows = [
        f"\\texttt{{FittedQ}} (Frozen $\\le 20$c) + Policy-CP & {fq_e_p['mean_cycles']:.2f} & {fq_e_p['mean_hours']:.1f} & {fq_e_p['logL_mae']:.4f} & {fq_e_p['joint_picp90_pct']:.2f}\\% / {fq_e_p['joint_picp90_acc_pct']:.2f}\\% & {fq_e_p['life_picp90_pct']:.2f}\\% / {fq_e_p['life_picp90_acc_pct']:.2f}\\% & 0.00\\% & {fq_e_p['common_accepted_winkler90']:.3f} & 0 \\\\",
        f"\\texttt{{FittedQ}} (Frozen $\\le 20$c) + Global Grid CP & {fq_e_g['mean_cycles']:.2f} & {fq_e_g['mean_hours']:.1f} & {fq_e_g['logL_mae']:.4f} & {fq_e_g['joint_picp90_pct']:.2f}\\% / {fq_e_g['joint_picp90_acc_pct']:.2f}\\% & {fq_e_g['life_picp90_pct']:.2f}\\% / {fq_e_g['life_picp90_acc_pct']:.2f}\\% & 0.00\\% & {fq_e_g['common_accepted_winkler90']:.3f} & 0 \\\\",
        f"\\textbf{{\\texttt{{FittedQ}} (Frozen $\\le 20$c) + RBF-WCP}} & {fq_e_w['mean_cycles']:.2f} & {fq_e_w['mean_hours']:.1f} & {fq_e_w['logL_mae']:.4f} & {fq_e_w['joint_picp90_pct']:.2f}\\% / {fq_e_w['joint_picp90_acc_pct']:.2f}\\% & {fq_e_w['life_picp90_pct']:.2f}\\% / {fq_e_w['life_picp90_acc_pct']:.2f}\\% & {fq_e_w['inf_rate_pct']:.2f}\\% & {fq_e_w['common_accepted_winkler90']:.3f} & 0 \\\\",
        r"\midrule",
        f"\\texttt{{SimplexVoI}} ($\\theta{{=}}0.38$) + RBF-WCP & {sv38_e['mean_cycles']:.2f} & {sv38_e['mean_hours']:.1f} & {sv38_e['logL_mae']:.4f} & {sv38_e['joint_picp90_pct']:.2f}\\% / {sv38_e['joint_picp90_acc_pct']:.2f}\\% & {sv38_e['life_picp90_pct']:.2f}\\% / {sv38_e['life_picp90_acc_pct']:.2f}\\% & {sv38_e['inf_rate_pct']:.2f}\\% & {sv38_e['common_accepted_winkler90']:.3f} & 0 \\\\",
        f"\\texttt{{SimplexVoI}} ($\\theta{{=}}0.32$, matched) + RBF-WCP & {sv32_e['mean_cycles']:.2f} & {sv32_e['mean_hours']:.1f} & {sv32_e['logL_mae']:.4f} & {sv32_e['joint_picp90_pct']:.2f}\\% / {sv32_e['joint_picp90_acc_pct']:.2f}\\% & {sv32_e['life_picp90_pct']:.2f}\\% / {sv32_e['life_picp90_acc_pct']:.2f}\\% & {sv32_e['inf_rate_pct']:.2f}\\% & {sv32_e['common_accepted_winkler90']:.3f} & 0 \\\\",
        f"+ 4-bit \\texttt{{Qwen2.5-7B-Instruct}} + RBF-WCP & {llm_e['mean_cycles']:.2f} & {llm_e['mean_hours']:.1f} & {llm_e['logL_mae']:.4f} & {llm_e['joint_picp90_pct']:.2f}\\% / {llm_e['joint_picp90_acc_pct']:.2f}\\% & {llm_e['life_picp90_pct']:.2f}\\% / {llm_e['life_picp90_acc_pct']:.2f}\\% & {llm_e['inf_rate_pct']:.2f}\\% & {llm_e['common_accepted_winkler90']:.3f} & {peak_mib/1024.0:.2f}\\,GiB ({peak_mib*(1024.0**2)/1e9:.2f}\\,GB) \\\\",
        f"Exploratory Uniform ($\\theta{{=}}0.90$) + RBF-WCP & \\textbf{{{sv90_e['mean_cycles']:.2f}}} & \\textbf{{{sv90_e['mean_hours']:.1f}}} & \\textbf{{{sv90_e['logL_mae']:.4f}}} & \\textbf{{{sv90_e['joint_picp90_pct']:.2f}\\% / {sv90_e['joint_picp90_acc_pct']:.2f}\\%}} & \\textbf{{{sv90_e['life_picp90_pct']:.2f}\\% / {sv90_e['life_picp90_acc_pct']:.2f}\\%}} & {sv90_e['inf_rate_pct']:.2f}\\% & \\textbf{{{sv90_e['common_accepted_winkler90']:.3f}}} & 0 \\\\",
    ]

    tab6 = (
        r"""\begin{table}[htbp]
\centering
\caption{Held-out 6-dataset external evaluation (\ExternalCells\ cells, post-$0\,^\circ\mathrm{C}$ \texttt{CALB} restoration, zero training or calibration contact). \textbf{Panel~A:} Per-dataset breakdown for primary dev-frozen \texttt{FittedQ} comparing \texttt{Global Grid CP} against the empirical \texttt{RBF-WCP} heuristic (reporting both full-cohort and accepted-set conditional coverage, plus exact finite-mass abstention where $\sum w_j < 9$; ESS-only abstention is $0.00\%$ identically). \textbf{Panel~B:} Cohort-level external comparison including \texttt{4-bit Qwen2.5-7B-Instruct} and exploratory uniform $\theta = 0.90$ (common-accepted $\mathrm{Winkler}_{90}$ evaluated on identical non-abstained cells; LLM vs.\ $\theta=0.90$ paired $\Delta\mathrm{MAE} = DELTAQ$, 95\% CI $[QLO, QHI]$, $p = QPVAL$). Qwen thresholds and whole-device peak memory come from the QSOURCE run.}
\label{tab:external_and_llm}
\resizebox{\textwidth}{!}{%
\begin{tabular}{@{}llcccccccc@{}}
\toprule
\multicolumn{10}{@{}l}{\textbf{Panel A: Per-Dataset Held-Out External Transfer for Primary Dev-Frozen \texttt{FittedQ} (25 CV Models)}} \\
\midrule
Dataset & Chemistry (EOL) & $n$ & $\bar{\tau}$ (cyc) & Mean h & $\ln(1{+}L)$ MAE & Global Joint & RBF-WCP Joint (Full / Acc.) & RBF-WCP Life (Full / Acc.) & Abst.\ ($\sum w_j{<}9$) \\
\midrule
"""
        + "\n".join(t6a_rows)
        + r"""
\bottomrule
\end{tabular}%
}

\vspace{0.55em}
\resizebox{\textwidth}{!}{%
\begin{tabular}{@{}lcccccccc@{}}
\toprule
\multicolumn{9}{@{}l}{\textbf{Panel B: Cohort-Level External Comparison (183 Cells, Weighted) and 4-Bit LLM Meta-Controller Ablation}} \\
\midrule
External Policy & $\bar{\tau}$ (cyc) & Mean h & $\ln(1{+}L)$ MAE & Joint Cov.\ (Full / Acc.) & Life Cov.\ (Full / Acc.) & Abst.\ (\%) & Com.-Acc.\ $\mathrm{Winkler}_{90}$ & GPU usage \\
\midrule
"""
        + "\n".join(t6b_rows)
        + r"""
\bottomrule
\end{tabular}%
}
\end{table}
"""
    )
    q_vs_90 = x12_b["llm_vs_sv90_exploratory"]
    tab6 = (tab6.replace("DELTAQ", f"{q_vs_90['mean_diff']:+.4f}")
                .replace("QLO", f"{q_vs_90['ci95_lo']:+.4f}")
                .replace("QHI", f"{q_vs_90['ci95_hi']:+.4f}")
                .replace("QPVAL", f"{q_vs_90['p_value']:.4f}")
                .replace("QSOURCE", qwen["source"]))
    (TABLES_DIR / "tab6_external_and_llm.tex").write_text(tab6, encoding="utf-8")

    print(f"SUCCESS: Exported {len(macros)} pure-letter macros -> {MACROS_PATH}")
    print(f"SUCCESS: Exported 7 clean LaTeX tables -> {TABLES_DIR}")


if __name__ == "__main__":
    main()
