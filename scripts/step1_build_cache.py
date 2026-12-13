"""Build causal checkpoint features and four-way splits from BatteryLife ZIPs.

Source files are read only. Use --force to refresh the per-dataset caches.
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

import hw_guard  # MUST be imported before numpy/scipy!

GUARD = hw_guard.GLOBAL_HW_GUARD

import argparse
import gc
import hashlib
import json
import pickle
import time
from zipfile import ZipFile

import numpy as np

try:
    from numba import njit
except ImportError:
    def njit(fn):  # type: ignore
        return fn

from src import activebatt_config as cfg

CURVE_U = np.linspace(0.05, 0.95, cfg.N_CURVE_GRID, dtype=np.float64)


@njit
def _find_primary_epoch(v: np.ndarray, i: np.ndarray, qd: np.ndarray, t: np.ndarray, qnom: float):
    n = len(v)
    chg_thresh = 0.01 * qnom
    best_start, best_end, best_span, best_qmax = -1, -1, -1.0, 0.0
    in_ep = False
    saw_chg = False
    ep_start = 0
    seg_qmin, seg_qmax = 0.0, 0.0
    for j in range(n):
        ij = i[j]
        if np.isfinite(ij) and ij > chg_thresh:
            if in_ep:
                saw_chg = True
            continue
        vj, qj, tj = v[j], qd[j], t[j]
        if not (ij < 0.0 and np.isfinite(qj) and qj >= 0.0 and 0.1 < vj < 6.0 and np.isfinite(tj)):
            continue
        if in_ep and saw_chg:
            saw_chg = False
            if qj < seg_qmax:
                span = seg_qmax - seg_qmin
                if span > best_span or (span == best_span and seg_qmax > best_qmax):
                    best_start, best_end, best_span, best_qmax = ep_start, j, span, seg_qmax
                in_ep = False
        if not in_ep:
            in_ep = True
            saw_chg = False
            ep_start = j
            seg_qmin = qj
            seg_qmax = qj
        elif qj > seg_qmax:
            seg_qmax = qj
    if in_ep:
        span = seg_qmax - seg_qmin
        if span > best_span or (span == best_span and seg_qmax > best_qmax):
            best_start, best_end, best_span, best_qmax = ep_start, n, span, seg_qmax
    return best_start, best_end, best_qmax


def primary_discharge_metrics(
    v: np.ndarray,
    i: np.ndarray,
    qd: np.ndarray,
    qc: np.ndarray,
    t: np.ndarray,
    temp: np.ndarray,
    qnom: float,
) -> tuple[float, float, float, float, bool, np.ndarray]:
    """Charge-separated primary-epoch discharge capacity, affine-invariant 32-pt V_aff(u),
    coulombic efficiency, normalized discharge C-rate, and temperature validity."""
    n = len(v)
    if n < 5:
        return np.nan, np.nan, np.nan, np.nan, False, np.full(cfg.N_CURVE_GRID, np.nan)

    best_start, best_end, best_qmax = _find_primary_epoch(v, i, qd, t, qnom)

    if best_start < 0 or best_qmax <= 0.0:
        return np.nan, np.nan, np.nan, np.nan, False, np.full(cfg.N_CURVE_GRID, np.nan)

    # Extract strictly increasing discharge capacity samples inside primary epoch
    sl_v = v[best_start:best_end]
    sl_i = i[best_start:best_end]
    sl_q = qd[best_start:best_end]
    sl_t = t[best_start:best_end]
    valid_d = (sl_i < 0.0) & np.isfinite(sl_q) & (sl_q >= 0.0) & (sl_v > 0.1) & (sl_v < 6.0) & np.isfinite(sl_t)
    qv = sl_q[valid_d]
    vv = sl_v[valid_d]
    iv = sl_i[valid_d]
    if len(qv) < 5:
        return best_qmax, np.nan, np.nan, np.nan, False, np.full(cfg.N_CURVE_GRID, np.nan)

    # Monotone high-water-mark filter on qv
    hwm = np.maximum.accumulate(qv)
    keep = np.empty(len(qv), dtype=bool)
    keep[0] = True
    keep[1:] = hwm[1:] > hwm[:-1]
    qv_m = qv[keep]
    vv_m = vv[keep]
    q_span = float(qv_m[-1] - qv_m[0])
    if len(qv_m) < 4 or q_span <= 1e-12:
        return best_qmax, np.nan, np.nan, np.nan, False, np.full(cfg.N_CURVE_GRID, np.nan)

    u_norm = (qv_m - qv_m[0]) / q_span
    v_interp = np.interp(CURVE_U, u_norm, vv_m)
    v_lo, v_hi = float(np.min(v_interp)), float(np.max(v_interp))
    if v_hi - v_lo > 1e-9:
        v_aff = (v_interp - v_lo) / (v_hi - v_lo)
    else:
        v_aff = np.full(cfg.N_CURVE_GRID, 0.5, dtype=np.float64)

    # Charge capacity for scale-invariant coulombic efficiency
    q_chg_valid = qc[np.isfinite(qc) & (qc >= 0.0)]
    q_chg_max = float(np.max(q_chg_valid)) if len(q_chg_valid) > 0 else best_qmax
    ce = float(np.clip(best_qmax / max(q_chg_max, 1e-12), 0.5, 1.5))

    # Scale-invariant discharge C-rate
    c_rate = float(np.clip(np.median(np.abs(iv)) / max(qnom, 1e-12), 0.0, 20.0))

    # Temperature validity & masked normalized value
    has_temp = False
    t_norm = 0.0
    if temp.size == n:
        sl_temp = temp[best_start:best_end][valid_d]
        tok = sl_temp[np.isfinite(sl_temp) & (sl_temp > -40.0) & (sl_temp < 120.0)]
        if len(tok) >= 3:
            t_med = float(np.median(tok))
            # Strictly per-cycle temperature normalization (preserves genuine 0 C chambers such as CALB_0_*)
            t_norm = (t_med - 25.0) / 25.0
            has_temp = True

    return best_qmax, ce, c_rate, t_norm, has_temp, v_aff


def process_cell(lab: str, member_name: str, obj: dict, official_eol: int) -> dict | None:
    cd = obj.get("cycle_data") or []
    if len(cd) < 10 or official_eol <= 10:
        return None
    qnom, vlo_spec, vhi_spec = cfg.resolve_nameplate(lab, member_name, obj)
    grp = cfg.protocol_group(lab, member_name, obj)

    # We need cycles 1..T_MAX for inputs, plus cycles up to T_MAX + SOH_HORIZON for y_soh_fut
    max_needed = min(len(cd), cfg.T_MAX + cfg.SOH_HORIZON + 2)
    q_all = np.full(max_needed, np.nan, dtype=np.float64)
    ce_all = np.full(cfg.T_MAX, np.nan, dtype=np.float64)
    cr_all = np.full(cfg.T_MAX, np.nan, dtype=np.float64)
    tn_all = np.full(cfg.T_MAX, 0.0, dtype=np.float64)
    mt_all = np.zeros(cfg.T_MAX, dtype=np.float64)
    vaff_all = np.full((cfg.T_MAX, cfg.N_CURVE_GRID), np.nan, dtype=np.float64)
    dur_hr_all = np.full(cfg.T_MAX, np.nan, dtype=np.float64)

    for idx in range(max_needed):
        cyc = cd[idx]
        v = np.asarray(cyc.get("voltage_in_V") or (), dtype=np.float64)
        i = np.asarray(cyc.get("current_in_A") or (), dtype=np.float64)
        qd = np.asarray(cyc.get("discharge_capacity_in_Ah") or (), dtype=np.float64)
        qc = np.asarray(cyc.get("charge_capacity_in_Ah") or (), dtype=np.float64)
        t = np.asarray(cyc.get("time_in_s") or (), dtype=np.float64)
        if v.ndim != 1 or len(v) < 5 or not (len(i) == len(v) == len(qd) == len(t)):
            continue
        if len(qc) != len(v):
            qc = np.zeros_like(qd)
        temp_raw = cyc.get("temperature_in_C")
        temp = np.asarray(temp_raw, dtype=np.float64) if temp_raw is not None else np.empty(0)
        if temp.shape != v.shape:
            temp = np.empty(0)

        qmax, ce, cr, tn, ht, vaff = primary_discharge_metrics(v, i, qd, qc, t, temp, qnom)
        if np.isfinite(qmax) and qmax > 0.0:
            q_all[idx] = qmax
        if idx < cfg.T_MAX and np.isfinite(qmax) and qmax > 0.0 and np.isfinite(vaff).all():
            ce_all[idx] = ce
            cr_all[idx] = cr
            tn_all[idx] = tn
            mt_all[idx] = 1.0 if ht else 0.0
            vaff_all[idx] = vaff
            t_fin = t[np.isfinite(t)]
            if len(t_fin) >= 2:
                dt_s = float(t_fin[-1] - t_fin[0])
                if 10.0 <= dt_s <= 200000.0:
                    dur_hr_all[idx] = dt_s / 3600.0

    # First valid cycle within first 5 cycles serves as cycle-1 causal anchor (strictly causal!)
    valid_early = np.where(np.isfinite(q_all[:5]) & (q_all[:5] > 0.0) & np.isfinite(vaff_all[:5, 0]))[0]
    if len(valid_early) == 0:
        return None
    anchor = int(valid_early[0])
    q0 = float(q_all[anchor])
    vaff0 = vaff_all[anchor].copy()

    # Strictly per-cycle temperature validity (zero cross-cycle lookahead, preserves genuine 0 C chambers e.g. CALB_0_*!)
    seq = np.zeros((cfg.T_MAX, cfg.N_SEQ_CHANNELS), dtype=np.float32)
    cyc_valid = np.zeros(cfg.T_MAX, dtype=np.int8)
    m_t_seq = np.zeros(cfg.T_MAX, dtype=np.int8)
    cyc_dur_hr = np.zeros(cfg.T_MAX, dtype=np.float32)
    last_good_dur = float(dur_hr_all[anchor]) if np.isfinite(dur_hr_all[anchor]) else 1.0

    running_min_qrel = np.inf
    prev_qrel = 1.0
    last_good_vaff = vaff0.copy()
    last_good_qrel = 1.0
    last_good_ce = 1.0
    last_good_cr = 1.0

    # Strictly causal build over cycles k = 1..T_MAX (index k-1); mask out cycles >= official_eol!
    for idx in range(cfg.T_MAX):
        cyc_num = idx + 1
        if cyc_num >= official_eol:
            # Do not leak post-EOL cycles into active prefix features
            break
        ok = (idx < len(q_all)) and np.isfinite(q_all[idx]) and q_all[idx] > 0.0 and np.isfinite(vaff_all[idx, 0])
        if ok:
            qrel = float(np.clip(q_all[idx] / q0, 0.2, 2.0))
            vaff = vaff_all[idx]
            ce = float(ce_all[idx]) if np.isfinite(ce_all[idx]) else last_good_ce
            cr = float(cr_all[idx]) if np.isfinite(cr_all[idx]) else last_good_cr
            cyc_valid[idx] = 1
            last_good_qrel, last_good_vaff, last_good_ce, last_good_cr = qrel, vaff, ce, cr
        else:
            # Causal forward-fill only from past cycles (never future!)
            qrel, vaff, ce, cr = last_good_qrel, last_good_vaff, last_good_ce, last_good_cr

        dq = 0.0 if idx == 0 else (qrel - prev_qrel)
        prev_qrel = qrel
        if qrel < running_min_qrel:
            running_min_qrel = qrel
        cum_fade = 1.0 - qrel
        cum_reb = max(0.0, qrel - running_min_qrel)

        v_mean = float(np.mean(vaff))
        v_std = float(np.std(vaff))
        v_q25 = float(vaff[int(0.25 * (cfg.N_CURVE_GRID - 1))])
        v_q50 = float(vaff[int(0.50 * (cfg.N_CURVE_GRID - 1))])
        v_q75 = float(vaff[int(0.75 * (cfg.N_CURVE_GRID - 1))])
        dv_mid = (v_q75 - v_q25) / 0.5
        diff_vec = vaff - vaff0
        v_diff_l2 = float(np.sqrt(np.mean(diff_vec * diff_vec)))
        v_diff_signed = float(np.mean(diff_vec))

        mt = int(mt_all[idx] > 0.5)
        t_masked = float(tn_all[idx]) if mt else 0.0
        m_t_seq[idx] = mt
        if np.isfinite(dur_hr_all[idx]):
            last_good_dur = float(dur_hr_all[idx])
        cyc_dur_hr[idx] = last_good_dur

        seq[idx] = np.array(
            [
                qrel,
                dq,
                cum_fade,
                cum_reb,
                ce,
                v_mean,
                v_std,
                v_q25,
                v_q50,
                v_q75,
                dv_mid,
                v_diff_l2,
                v_diff_signed,
                cr,
                t_masked,
            ],
            dtype=np.float32,
        )

    # Require at least 5 valid cycles in first 10 cycles
    if int(cyc_valid[:10].sum()) < 5:
        return None

    # Build checkpoint alive masks & future SOH(t+50) targets
    m_cnt = len(cfg.CHECKPOINTS)
    alive_mask = np.zeros(m_cnt, dtype=np.int8)
    y_soh_fut = np.zeros(m_cnt, dtype=np.float32)
    m_soh_fut = np.zeros(m_cnt, dtype=np.int8)

    for mi, cp in enumerate(cfg.CHECKPOINTS):
        if cp < official_eol:
            alive_mask[mi] = 1
            fut_idx = cp + cfg.SOH_HORIZON - 1
            if (cp + cfg.SOH_HORIZON) <= official_eol and fut_idx < len(q_all) and np.isfinite(q_all[fut_idx]):
                soh_val = float(np.clip(q_all[fut_idx] / q0 * 100.0, 20.0, 150.0))
                y_soh_fut[mi] = soh_val
                m_soh_fut[mi] = 1

    if int(alive_mask[0]) == 0:
        return None

    return {
        "cell_id": Path(member_name).stem,
        "lab": lab,
        "group": grp,
        "eol_cycle": int(official_eol),
        "y_life": float(np.log1p(official_eol)),
        "q_nom": float(qnom),
        "v_lo_spec": float(vlo_spec),
        "v_hi_spec": float(vhi_spec),
        "seq": seq,
        "cyc_valid": cyc_valid,
        "m_t_seq": m_t_seq,
        "cyc_dur_hr": cyc_dur_hr,
        "n_recorded_cycles": int(len(cd)),
        "alive_mask": alive_mask,
        "y_soh_fut": y_soh_fut,
        "m_soh_fut": m_soh_fut,
    }


def extract_lab_records(lab: str, raw_dir: Path, per_lab_dir: Path, force: bool = False) -> list[dict]:
    per_lab_dir.mkdir(parents=True, exist_ok=True)
    cache_p = per_lab_dir / f"{lab}.pkl"
    if cache_p.is_file() and not force:
        with open(cache_p, "rb") as f:
            records = pickle.load(f)
        print(f"  [{lab:10s}] resumed={len(records):3d} from per-lab cache", flush=True)
        return records
    labels = cfg.load_label_map(lab, raw_dir)
    zpath = cfg.archive_path(lab, raw_dir)
    records: list[dict] = []
    skipped = 0
    with ZipFile(zpath) as zf:
        members = sorted([n for n in zf.namelist() if n.endswith(".pkl")])
        for idx, m in enumerate(members):
            base = Path(m).name
            stem = Path(m).stem
            eol = labels.get(base, labels.get(stem))
            if eol is None or eol <= 10:
                continue
            obj = pickle.loads(zf.read(m))
            rec = process_cell(lab, m, obj, int(eol))
            if rec is not None:
                records.append(rec)
            else:
                skipped += 1
            if (idx + 1) % 30 == 0:
                GUARD.check(f"build_{lab}_{idx+1}")
    tmp_p = cache_p.with_suffix(".pkl.tmp")
    with open(tmp_p, "wb") as f:
        pickle.dump(records, f, protocol=pickle.HIGHEST_PROTOCOL)
    tmp_p.replace(cache_p)
    print(f"  [{lab:10s}] extracted={len(records):3d} / labeled={len(labels):3d} (skipped={skipped})", flush=True)
    return records


def pack_records(records: list[dict], is_internal: bool) -> dict:
    n = len(records)
    labs = np.array([r["lab"] for r in records])
    groups = np.array([r["group"] for r in records])
    out = {
        "cell_id": np.array([r["cell_id"] for r in records]),
        "lab": labs,
        "group": groups,
        "eol_cycle": np.array([r["eol_cycle"] for r in records], dtype=np.int32),
        "y_life": np.array([r["y_life"] for r in records], dtype=np.float32),
        "q_nom": np.array([r["q_nom"] for r in records], dtype=np.float32),
        "v_lo_spec": np.array([r["v_lo_spec"] for r in records], dtype=np.float32),
        "v_hi_spec": np.array([r["v_hi_spec"] for r in records], dtype=np.float32),
        "X_seq": np.stack([r["seq"] for r in records], axis=0).astype(np.float32),
        "cyc_valid": np.stack([r["cyc_valid"] for r in records], axis=0).astype(np.int8),
        "m_t_seq": np.stack([r["m_t_seq"] for r in records], axis=0).astype(np.int8),
        "cyc_dur_hr": np.stack([r["cyc_dur_hr"] for r in records], axis=0).astype(np.float32),
        "n_recorded_cycles": np.array([r["n_recorded_cycles"] for r in records], dtype=np.int32),
        "alive_mask": np.stack([r["alive_mask"] for r in records], axis=0).astype(np.int8),
        "y_soh_fut": np.stack([r["y_soh_fut"] for r in records], axis=0).astype(np.float32),
        "m_soh_fut": np.stack([r["m_soh_fut"] for r in records], axis=0).astype(np.int8),
        "checkpoints": np.array(cfg.CHECKPOINTS, dtype=np.int32),
    }
    if is_internal:
        out["splits_cv"] = cfg.make_4way_cv_splits(labs, n_splits=5, seed=cfg.FOLD_SEED)
        elig_group = np.isin(labs, list(cfg.GROUP_LABS))
        out["splits_group"] = cfg.make_4way_group_splits(labs, groups, elig_group, n_splits=5, seed=cfg.FOLD_SEED)
    return out


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description="Build compact read-only cache for idea009 ActiveBatt-Agent.")
    parser.add_argument("--raw-dir", type=str, default=None, help="Directory containing BatteryLife processed ZIPs.")
    parser.add_argument("--out-dir", type=str, default=str(cfg.CACHE_DIR), help="Output cache directory.")
    parser.add_argument("--force", action="store_true", help="Rebuild all per-lab caches from raw zips.")
    args = parser.parse_args()

    t0 = time.monotonic()
    raw_dir = cfg.resolve_raw_dir(args.raw_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Building idea009 cache read-only from: {raw_dir}", flush=True)

    per_lab_dir = out_dir / "per_lab"
    internal_records: list[dict] = []
    for lab in cfg.INTERNAL_LABS:
        internal_records.extend(extract_lab_records(lab, raw_dir, per_lab_dir, force=args.force))
        gc.collect()
        GUARD.check(f"after_{lab}")

    external_records: list[dict] = []
    for lab in cfg.EXTERNAL_LABS:
        external_records.extend(extract_lab_records(lab, raw_dir, per_lab_dir, force=args.force))
        gc.collect()
        GUARD.check(f"after_{lab}")

    int_pack = pack_records(internal_records, is_internal=True)
    ext_pack = pack_records(external_records, is_internal=False)

    int_path = out_dir / "activebatt_internal_7labs.npz"
    ext_path = out_dir / "activebatt_external_6labs.npz"
    np.savez_compressed(int_path, **int_pack)
    np.savez_compressed(ext_path, **ext_pack)

    # Also build one single bundled NPZ for ultra-convenient 1-file Google Drive upload!
    bundle = {f"int_{k}": v for k, v in int_pack.items()}
    bundle.update({f"ext_{k}": v for k, v in ext_pack.items()})
    bundle_path = out_dir / "cache_009_activebatt.npz"
    np.savez_compressed(bundle_path, **bundle)

    # Audit per-lab cal_cp counts across all 5 CV folds
    cv_cal_min_per_lab = {}
    for lab in cfg.INTERNAL_LABS:
        m = int_pack["lab"] == lab
        cals = [int((int_pack["splits_cv"][f, m] == 2).sum()) for f in range(5)]
        cv_cal_min_per_lab[lab] = {"total": int(m.sum()), "min_n_cal_cv": min(cals), "cals_by_fold": cals}

    grp_summary = {}
    for lab in cfg.GROUP_LABS:
        m = int_pack["lab"] == lab
        g_cnt = int(len(np.unique(int_pack["group"][m])))
        cals = [int((int_pack["splits_group"][f, m] == 2).sum()) for f in range(5)]
        grp_summary[lab] = {"cells": int(m.sum()), "n_groups": g_cnt, "min_n_cal_grp": min(cals)}

    ext_summary = {lab: int((ext_pack["lab"] == lab).sum()) for lab in cfg.EXTERNAL_LABS}

    manifest = {
        "idea_id": "idea009",
        "slug": "ActiveBatt-Agent",
        "checkpoints": list(cfg.CHECKPOINTS),
        "t_max": cfg.T_MAX,
        "soh_horizon": cfg.SOH_HORIZON,
        "seq_channels": list(cfg.SEQ_CHANNEL_NAMES),
        "internal_n_cells": int(len(internal_records)),
        "external_n_cells": int(len(external_records)),
        "total_n_cells": int(len(internal_records) + len(external_records)),
        "internal_labs_summary": cv_cal_min_per_lab,
        "group_labs_summary": grp_summary,
        "external_labs_summary": ext_summary,
        "files": {
            "internal_npz": {
                "path": str(int_path.name),
                "size_mb": round(int_path.stat().st_size / 1e6, 3),
                "sha256": sha256_file(int_path),
            },
            "external_npz": {
                "path": str(ext_path.name),
                "size_mb": round(ext_path.stat().st_size / 1e6, 3),
                "sha256": sha256_file(ext_path),
            },
            "colab_bundle_npz": {
                "path": str(bundle_path.name),
                "size_mb": round(bundle_path.stat().st_size / 1e6, 3),
                "sha256": sha256_file(bundle_path),
            },
        },
        "elapsed_sec": round(time.monotonic() - t0, 2),
        "hw_guard": GUARD.summary_dict(),
    }
    manifest_path = out_dir / "manifest_009.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, allow_nan=False), encoding="utf-8")
    print(
        f"DONE in {manifest['elapsed_sec']}s! Internal={manifest['internal_n_cells']}, "
        f"External={manifest['external_n_cells']}, Bundle={manifest['files']['colab_bundle_npz']['size_mb']} MB",
        flush=True,
    )


if __name__ == "__main__":
    main()
