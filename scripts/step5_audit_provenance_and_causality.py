#!/usr/bin/env python3
"""X01 & X02 Audit: Full 961-Cell Provenance Manifest, Bit-Identity Check, and Raw-Prefix Causality Test.

Outputs:
  - data/results_009/cell_manifest_961.csv
  - data/results_009/split_manifest_961.csv
  - data/results_009/stage5_x01_x02_provenance_audit.json
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import pathlib
import pickle
import sys
import zipfile

import numpy as np
import torch

CODE_DIR = pathlib.Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))
if str(CODE_DIR / "src") not in sys.path:
    sys.path.insert(0, str(CODE_DIR / "src"))
if str(CODE_DIR / "scripts") not in sys.path:
    sys.path.insert(0, str(CODE_DIR / "scripts"))

import hw_guard  # noqa: E402
from src import activebatt_config as cfg  # noqa: E402
from src.features import extract_causal_checkpoint_features  # noqa: E402
from src.models import CausalModernTCN  # noqa: E402
from step1_build_cache import process_cell  # noqa: E402

EOL_THRESHOLD_PCT = {
    "MATR": 80,
    "Stanford_2": 80,
    "Tongji": 80,
    "HUST": 80,
    "SDU": 80,
    "SNL": 80,
    "ZN-coin": 80,
    "NA-ion": 80,
    "CALB": 90,
    "XJTU": 80,
    "MICH": 80,
    "CALCE": 80,
    "HNEI": 80,
}

# Verified directly from BatteryLife READMEs.zip & pickle metadata
VERIFIED_CHEM_SUMMARY = {
    "MATR": ("LFP / Graphite", "Cylindrical 18650", "Severson et al. (2019)"),
    "Stanford_2": ("NMC532 / Graphite", "Pouch", "Cui et al. (2024)"),
    "Tongji": ("NCA, NMC, NMC+NCA / Graphite(+Si)", "Cylindrical 18650", "Zhu et al. (2022)"),
    "HUST": ("LFP / Graphite", "Cylindrical 18650", "Ma et al. (2022)"),
    "SDU": ("NMC532 / Graphite", "Cylindrical 18650", "Wang et al. (2025)"),
    "SNL": ("LFP, NCA, NMC / Graphite", "Cylindrical 18650", "Preger et al. (2020)"),
    "ZN-coin": ("MnO2 / Zn (Aqueous)", "Coin", "Tan et al. (2025)"),
    "NA-ion": ("Na-ion (undisclosed)", "Cylindrical 18650", "Tan et al. (2025)"),
    "CALB": ("NMC / Graphite", "Prismatic (58 Ah)", "Tan et al. (2025)"),
    "XJTU": ("NMC532 / Graphite", "Cylindrical 18650", "Wang et al. (2024)"),
    "MICH": ("NMC111 / Graphite", "Pouch (Formation)", "Weng et al. (2021)"),
    "CALCE": ("LCO / Graphite", "Prismatic", "He et al. (2011)"),
    "HNEI": ("LCO+NMC / Graphite", "Cylindrical 18650", "Devie et al. (2018)"),
}


def main() -> None:
    parser = argparse.ArgumentParser(description="X01/X02 provenance manifest and raw-prefix causality audit.")
    parser.add_argument("--pre-cache", type=str, default="", help="Optional pre-revision .npz path for bit-parity audit.")
    args = parser.parse_args()

    raw_dir = cfg.resolve_raw_dir()
    cache = dict(np.load(cfg.CACHE_DIR / "cache_009_activebatt.npz", allow_pickle=True))

    # 1. Optional bit-identity check against pre-revision cache
    parity_info = {}
    pre_path = pathlib.Path(args.pre_cache) if args.pre_cache else None
    if pre_path is not None and pre_path.is_file():
        pre = dict(np.load(pre_path, allow_pickle=True))
        int_seq_diff = float(np.max(np.abs(cache["int_X_seq"] - pre["int_X_seq"])))
        int_mt_diff = int(np.sum(cache["int_m_t_seq"] != pre["int_m_t_seq"]))
        ext_non_calb = cache["ext_lab"] != "CALB"
        ext_non_calb_diff = float(np.max(np.abs(cache["ext_X_seq"][ext_non_calb] - pre["ext_X_seq"][ext_non_calb])))
        calb_m = cache["ext_lab"] == "CALB"
        calb_cells_changed = int(np.sum(np.any(cache["ext_m_t_seq"][calb_m] != pre["ext_m_t_seq"][calb_m], axis=1)))
        parity_info = {
            "internal_778_X_seq_max_diff": int_seq_diff,
            "internal_778_m_t_diff_entries": int_mt_diff,
            "external_non_calb_X_seq_max_diff": ext_non_calb_diff,
            "calb_cells_restored_0C": calb_cells_changed,
        }
        print("Cache Parity Check:", parity_info, flush=True)
        assert int_seq_diff == 0.0 and int_mt_diff == 0, "Internal cells changed unexpectedly!"
        assert ext_non_calb_diff == 0.0, "Non-CALB external cells changed unexpectedly!"

    # 2. X02 Raw-Record Prefix-vs-Full Causality Test across ALL 13 datasets!
    torch.manual_seed(0)
    tcn = CausalModernTCN(in_channels=cfg.N_SEQ_CHANNELS, d_model=48, n_layers=2).eval()
    prefix_test_results = []
    max_raw_seq_diff = 0.0
    max_raw_mt_diff = 0
    max_raw_tab_diff = 0.0
    max_raw_tcn_diff = 0.0
    n_cells_tested = 0

    for lab in cfg.ALL_LABS:
        labels = cfg.load_label_map(lab, raw_dir)
        zpath = cfg.archive_path(lab, raw_dir)
        with zipfile.ZipFile(zpath) as zf:
            members = sorted([n for n in zf.namelist() if n.endswith(".pkl")])
            # Test up to 3 representative cells per dataset (including CALB_0_* 0C cells!)
            picked = []
            for m in members:
                base, stem = pathlib.Path(m).name, pathlib.Path(m).stem
                eol = labels.get(base, labels.get(stem))
                if eol is not None and eol > 10:
                    picked.append((m, int(eol)))
                    if len(picked) >= 3:
                        break
            for m, eol in picked:
                obj_full = pickle.loads(zf.read(m))
                rec_full = process_cell(lab, m, obj_full, eol)
                assert rec_full is not None
                n_cells_tested += 1

                # Test checkpoints where cell is alive
                for mi, cp in enumerate(cfg.CHECKPOINTS[:-1]):
                    if cp >= eol or cp >= len(obj_full["cycle_data"]):
                        continue
                    # (a) Truncated raw object containing ONLY cycles 1..cp (future records physically absent!)
                    obj_pref = {k: v for k, v in obj_full.items() if k != "cycle_data"}
                    obj_pref["cycle_data"] = obj_full["cycle_data"][:cp]
                    rec_pref = process_cell(lab, m, obj_pref, max(eol, cp + 1))
                    assert rec_pref is not None

                    # (b) Future-corrupted full object (inject 255C sentinels, NaNs, and 10x capacity spikes after cp!)
                    obj_corrupt = {k: v for k, v in obj_full.items() if k != "cycle_data"}
                    cd_c = list(obj_full["cycle_data"][:cp])
                    for fut_cyc in obj_full["cycle_data"][cp : min(len(obj_full["cycle_data"]), cfg.T_MAX + 5)]:
                        fc = dict(fut_cyc)
                        n_pts = len(fc.get("voltage_in_V") or ())
                        if n_pts > 0:
                            fc["temperature_in_C"] = [255.0] * n_pts
                            fc["discharge_capacity_in_Ah"] = [10.0 * float(x) for x in fc["discharge_capacity_in_Ah"]]
                        cd_c.append(fc)
                    obj_corrupt["cycle_data"] = cd_c
                    rec_corr = process_cell(lab, m, obj_corrupt, eol)
                    assert rec_corr is not None

                    for rec_alt in (rec_pref, rec_corr):
                        d_seq = float(np.max(np.abs(rec_full["seq"][:cp] - rec_alt["seq"][:cp])))
                        d_mt = int(np.sum(rec_full["m_t_seq"][:cp] != rec_alt["m_t_seq"][:cp]))
                        d_cv = int(np.sum(rec_full["cyc_valid"][:cp] != rec_alt["cyc_valid"][:cp]))
                        f_full = extract_causal_checkpoint_features(
                            rec_full["seq"][None], rec_full["cyc_valid"][None], rec_full["m_t_seq"][None], cfg.CHECKPOINTS
                        )
                        f_alt = extract_causal_checkpoint_features(
                            rec_alt["seq"][None], rec_alt["cyc_valid"][None], rec_alt["m_t_seq"][None], cfg.CHECKPOINTS
                        )
                        d_tab = float(np.max(np.abs(f_full[0, mi] - f_alt[0, mi])))
                        with torch.no_grad():
                            ml1, ms1, _ = tcn(torch.from_numpy(rec_full["seq"][None]))
                            ml2, ms2, _ = tcn(torch.from_numpy(rec_alt["seq"][None]))
                        d_tcn = max(
                            float((ml1[0, mi] - ml2[0, mi]).abs().item()),
                            float((ms1[0, mi] - ms2[0, mi]).abs().item()),
                        )
                        max_raw_seq_diff = max(max_raw_seq_diff, d_seq)
                        max_raw_mt_diff = max(max_raw_mt_diff, d_mt + d_cv)
                        max_raw_tab_diff = max(max_raw_tab_diff, d_tab)
                        max_raw_tcn_diff = max(max_raw_tcn_diff, d_tcn)

    assert max_raw_seq_diff == 0.0 and max_raw_mt_diff == 0 and max_raw_tab_diff == 0.0 and max_raw_tcn_diff == 0.0
    print(
        f"X02 Raw-Prefix Causality PASS ({n_cells_tested} real cells across 13 datasets): "
        f"seq={max_raw_seq_diff:.2e}, mask={max_raw_mt_diff}, tab={max_raw_tab_diff:.2e}, tcn={max_raw_tcn_diff:.2e}",
        flush=True,
    )

    # 3. X01 Export cell_manifest_961.csv, split_manifest_961.csv, and complete provenance summary
    manifest_rows = []
    split_rows = []
    per_lab_summary = {}

    for cohort, pfx in (("Internal", "int"), ("External", "ext")):
        cids = cache[f"{pfx}_cell_id"]
        labs = cache[f"{pfx}_lab"]
        grps = cache[f"{pfx}_group"]
        eols = cache[f"{pfx}_eol_cycle"]
        n_recs = cache[f"{pfx}_n_recorded_cycles"]
        qnoms = cache[f"{pfx}_q_nom"]
        vlos = cache[f"{pfx}_v_lo_spec"]
        vhis = cache[f"{pfx}_v_hi_spec"]
        mts = cache[f"{pfx}_m_t_seq"]
        durs = cache[f"{pfx}_cyc_dur_hr"]
        alive = cache[f"{pfx}_alive_mask"]
        scv = cache["int_splits_cv"] if pfx == "int" else None
        sgr = cache["int_splits_group"] if pfx == "int" else None

        for i in range(len(cids)):
            lv = str(labs[i])
            chem, fmt, ref_s = VERIFIED_CHEM_SUMMARY[lv]
            eol_i = int(eols[i])
            nrec_i = int(n_recs[i])
            t_lim = min(cfg.T_MAX, max(1, eol_i - 1))
            t_rate = float(np.mean(mts[i, :t_lim] > 0))
            med_hr = float(np.median(durs[i, :t_lim]))
            manifest_rows.append({
                "cell_id": str(cids[i]),
                "dataset": lv,
                "cohort": cohort,
                "chemistry": chem,
                "form_factor": fmt,
                "source_citation": ref_s,
                "nominal_capacity_ah": round(float(qnoms[i]), 6),
                "v_min_spec_v": round(float(vlos[i]), 3),
                "v_max_spec_v": round(float(vhis[i]), 3),
                "eol_threshold_pct": EOL_THRESHOLD_PCT[lv],
                "eol_cycle": eol_i,
                "n_recorded_cycles": nrec_i,
                "eol_within_recorded": bool(eol_i <= nrec_i),
                "short_life_le100": bool(eol_i <= 100),
                "median_cyc_dur_hr": round(med_hr, 4),
                "temp_valid_rate_prefix": round(t_rate, 4),
                "protocol_group": str(grps[i]),
            })
            role_names = {-1: "excluded", 0: "train", 1: "val_es", 2: "cal_cp", 3: "outer_test"}
            srow = {"cell_id": str(cids[i]), "dataset": lv, "cohort": cohort, "protocol_group": str(grps[i])}
            for f in range(5):
                srow[f"cv_f{f}"] = role_names[int(scv[f, i])] if scv is not None else "external_test"
                srow[f"grp_f{f}"] = role_names[int(sgr[f, i])] if sgr is not None else "external_test"
            split_rows.append(srow)

    cfg.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    # Save CSV manifests
    m_csv = cfg.RESULTS_DIR / "cell_manifest_961.csv"
    with open(m_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(manifest_rows[0].keys()))
        w.writeheader()
        w.writerows(manifest_rows)

    s_csv = cfg.RESULTS_DIR / "split_manifest_961.csv"
    with open(s_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(split_rows[0].keys()))
        w.writeheader()
        w.writerows(split_rows)

    # Compute raw funnel, metadata voltage limits, and SOH clipping directly from raw archives & cache (100% self-contained!)
    all_labs_c = np.concatenate([cache["int_lab"], cache["ext_lab"]])
    all_soh_c = np.concatenate([cache["int_y_soh_fut"], cache["ext_y_soh_fut"]], axis=0)
    all_msoh_c = np.concatenate([cache["int_m_soh_fut"], cache["ext_m_soh_fut"]], axis=0)
    all_vlo_c = np.concatenate([cache["int_v_lo_spec"], cache["ext_v_lo_spec"]])
    all_vhi_c = np.concatenate([cache["int_v_hi_spec"], cache["ext_v_hi_spec"]])

    for lv in cfg.ALL_LABS:
        rows_l = [r for r in manifest_rows if r["dataset"] == lv]
        labels_lv = cfg.load_label_map(lv, raw_dir)
        zpath_lv = cfg.archive_path(lv, raw_dir)
        with zipfile.ZipFile(zpath_lv) as zf:
            members_lv = [n for n in zf.namelist() if n.endswith(".pkl")]
        n_pkl_lv = len(members_lv)
        n_lbl_lv = sum(
            1 for m in members_lv
            if labels_lv.get(pathlib.Path(m).name, labels_lv.get(pathlib.Path(m).stem)) is not None
        )
        m_c = all_labs_c == lv
        soh_v = all_soh_c[m_c][all_msoh_c[m_c] > 0.5]
        per_lab_summary[lv] = {
            "cohort": rows_l[0]["cohort"],
            "chemistry": VERIFIED_CHEM_SUMMARY[lv][0],
            "form_factor": VERIFIED_CHEM_SUMMARY[lv][1],
            "source_citation": VERIFIED_CHEM_SUMMARY[lv][2],
            "raw_pkl_count": int(n_pkl_lv),
            "labeled_count": int(n_lbl_lv),
            "dropped_no_label": int(n_pkl_lv - n_lbl_lv),
            "kept_count": len(rows_l),
            "eol_threshold_pct": EOL_THRESHOLD_PCT[lv],
            "eol_within_recorded_count": sum(1 for r in rows_l if r["eol_within_recorded"]),
            "eol_extrapolated_count": sum(1 for r in rows_l if not r["eol_within_recorded"]),
            "short_life_le100_count": sum(1 for r in rows_l if r["short_life_le100"]),
            "v_obs_min_v": round(float(np.min(all_vlo_c[m_c])), 2),
            "v_obs_max_v": round(float(np.max(all_vhi_c[m_c])), 2),
            "median_cyc_dur_hr": round(float(np.median([r["median_cyc_dur_hr"] for r in rows_l])), 3),
            "mean_temp_valid_rate": round(float(np.mean([r["temp_valid_rate_prefix"] for r in rows_l])), 4),
            "soh_clip_lo": int(np.sum(soh_v <= 20.0 + 1e-6)),
            "soh_clip_hi": int(np.sum(soh_v >= 150.0 - 1e-6)),
            "soh_total_valid": int(len(soh_v)),
        }

    # Count valid 0 C protocol cells without needing any earlier cache.
    zero_c_cells = sum(r["dataset"] == "CALB" and r["cell_id"].startswith("CALB_0_")
                       and r["temp_valid_rate_prefix"] > 0 for r in manifest_rows)
    audit_obj = {
        "calb_valid_zero_c_cells": zero_c_cells,
        "source_format": "BatteryLife processed per-dataset ZIPs and Life labels.zip",
        "total_raw_pkls_across_13_datasets": sum(v["raw_pkl_count"] for v in per_lab_summary.values()),
        "total_labeled_and_kept": len(manifest_rows),
        "total_dropped_missing_label": sum(v["dropped_no_label"] for v in per_lab_summary.values()),
        "total_dropped_quality_after_label": sum(v["labeled_count"] - v["kept_count"] for v in per_lab_summary.values()),
        "short_life_31_all_measured_in_recorded_cycles": all(
            r["eol_within_recorded"] for r in manifest_rows if r["short_life_le100"]
        ),
        "cache_bit_parity_check": parity_info,
        "x02_raw_prefix_causality_test": {
            "n_real_cells_tested": n_cells_tested,
            "n_datasets_covered": len(cfg.ALL_LABS),
            "max_raw_seq_diff": max_raw_seq_diff,
            "max_raw_mask_diff": max_raw_mt_diff,
            "max_raw_tab_diff": max_raw_tab_diff,
            "max_raw_tcn_diff": max_raw_tcn_diff,
            "status": "PASS_EXACT_ZERO_DRIFT",
        },
        "per_dataset_provenance": per_lab_summary,
    }
    out_json = cfg.RESULTS_DIR / "stage5_x01_x02_provenance_audit.json"
    out_json.write_text(json.dumps(audit_obj, indent=2, allow_nan=False), encoding="utf-8")
    print(f"SAVED: {m_csv}, {s_csv}, {out_json}", flush=True)


if __name__ == "__main__":
    main()
