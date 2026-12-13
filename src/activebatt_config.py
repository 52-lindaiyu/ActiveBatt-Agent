"""Configuration, dataset splits, and strict 4-way zero-leakage partitioning for idea009 (ActiveBatt-Agent)."""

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

import hashlib
import json
import math
import os
import re
from pathlib import Path
from typing import Dict, List, Tuple
from zipfile import ZipFile

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

WORKSPACE = Path(__file__).resolve().parents[1]
DEFAULT_RAW_DIR = Path(os.environ.get("BATTERY_RAW_ROOT") or WORKSPACE / "data/raw/BatteryLife")
CACHE_DIR = WORKSPACE / "data" / "cache_009"
RESULTS_DIR = WORKSPACE / "data" / "results_009"

INTERNAL_LABS: Tuple[str, ...] = (
    "MATR",
    "Stanford_2",
    "Tongji",
    "HUST",
    "SDU",
    "SNL",
    "ZN-coin",
)
GROUP_LABS: Tuple[str, ...] = ("MATR", "HUST", "Tongji", "SNL", "ZN-coin")
EXTERNAL_LABS: Tuple[str, ...] = ("NA-ion", "CALB", "XJTU", "MICH", "CALCE", "HNEI")
ALL_LABS: Tuple[str, ...] = INTERNAL_LABS + EXTERNAL_LABS

CHECKPOINTS: Tuple[int, ...] = (10, 20, 30, 40, 50, 60, 80, 100)
T_MAX: int = 100
SOH_HORIZON: int = 50
N_CURVE_GRID: int = 32
N_SEQ_CHANNELS: int = 15
FOLD_SEED: int = 2026
SEEDS: Tuple[int, ...] = (42, 123, 777, 2024, 3407)

SEQ_CHANNEL_NAMES: Tuple[str, ...] = (
    "q_rel",
    "dq_step",
    "cum_fade",
    "cum_rebound",
    "ce_ratio",
    "v_mean_aff",
    "v_std_aff",
    "v_q25_aff",
    "v_q50_aff",
    "v_q75_aff",
    "dv_mid_aff",
    "v_diff_l2",
    "v_diff_signed",
    "c_rate_dch",
    "t_norm_masked",
)

_STATIC_SPECS: Dict[str, Tuple[float, float, float]] = {
    "MATR": (1.10, 2.0, 3.6),
    "HUST": (1.10, 2.0, 3.6),
    "SDU": (2.40, 3.0, 4.2),
    "Stanford_2": (0.24, 3.0, 4.4),
    "MICH": (2.36, 3.0, 4.2),
    "XJTU": (2.00, 2.5, 4.2),
    "Tongji1": (3.50, 2.65, 4.2),
    "Tongji2": (3.50, 2.5, 4.2),
    "Tongji3": (2.50, 2.5, 4.2),
    "SNL_18650_LFP": (1.10, 2.0, 3.6),
    "SNL_18650_NCA": (3.20, 2.5, 4.2),
    "SNL_18650_NMC": (3.00, 2.0, 4.2),
    "ZN-coin": (0.0004, 0.8, 1.8),
    "NA-ion": (1.00, 2.0, 4.0),
    "CALB": (58.0, 2.2, 4.35),
    "CALCE": (1.10, 2.7, 4.2),
    "HNEI": (2.80, 3.0, 4.3),
}

_PROTOCOL_FIELDS = (
    "rate_in_C",
    "current_in_A",
    "voltage_in_V",
    "power_in_W",
    "start_voltage_in_V",
    "start_soc",
    "end_voltage_in_V",
    "end_soc",
)


def resolve_raw_dir(cli_raw_dir: str | Path | None = None) -> Path:
    return Path(cli_raw_dir) if cli_raw_dir is not None else DEFAULT_RAW_DIR


def archive_path(name: str, raw_dir: Path = DEFAULT_RAW_DIR) -> Path:
    direct = Path(raw_dir) / f"{name}.zip"
    if direct.is_file():
        return direct
    raise FileNotFoundError(f"Could not locate {name}.zip under {raw_dir}")


def load_label_map(lab: str, raw_dir: Path = DEFAULT_RAW_DIR) -> Dict[str, int]:
    with ZipFile(archive_path("Life labels", raw_dir)) as zf:
        data = json.loads(zf.read(f"Life labels/{lab}_labels.json").decode("utf-8"))
    out: Dict[str, int] = {}
    for name, life in data.items():
        clean_name = name.replace("-#", "--") if lab == "Tongji" else name
        if isinstance(life, (int, float)) and life > 0:
            out[clean_name] = int(round(life))
    return out


def resolve_nameplate(lab: str, cell_id: str, metadata: dict) -> Tuple[float, float, float]:
    key = lab
    fields = Path(cell_id).stem.split("_")
    if lab == "Tongji" and fields[0] in {"Tongji1", "Tongji2", "Tongji3"}:
        key = fields[0]
    if lab == "SNL" and fields[:2] == ["SNL", "18650"]:
        key = "_".join(fields[:3])
    defaults = _STATIC_SPECS.get(key, (1.0, 2.5, 4.2))
    vals: List[float] = []
    for fkey, fb in zip(
        ("nominal_capacity_in_Ah", "min_voltage_limit_in_V", "max_voltage_limit_in_V"),
        defaults,
    ):
        raw = metadata.get(fkey)
        v = math.nan if raw is None else float(raw)
        vals.append(fb if (not math.isfinite(v) or v <= 0.0) else v)
    return vals[0], vals[1], vals[2]


def protocol_group(lab: str, cell_id: str, metadata: dict) -> str:
    """Strictly label-blind protocol/replicate/batch grouping key (never uses EOL!)."""
    stem = Path(cell_id).stem
    if lab in EXTERNAL_LABS:
        return f"{lab}::external"
    if lab == "Tongji":
        m = re.fullmatch(r"(Tongji\d+_CY[^/]+)-(?:#|-)(\d+)", stem)
        return f"{lab}::{m.group(1)}" if m else f"{lab}::{stem}"
    if lab == "SNL":
        m = re.fullmatch(r"(SNL_[^/]+)_[a-z]", stem)
        return f"{lab}::{m.group(1)}" if m else f"{lab}::{stem}"
    if lab == "ZN-coin":
        # Strip hyphenated replicate suffix (e.g. ZN-coin_204-1/2/3 -> ZN-coin_204) so triplicates stay strictly grouped!
        parts = stem.split("_")
        if len(parts) >= 2:
            base_id = parts[1].split("-")[0]
            batch = f"{parts[0]}_{base_id}"
        else:
            batch = stem
        return f"{lab}::{batch}"
    if lab == "Stanford_2":
        return f"{lab}::common_protocol"
    if lab == "SDU":
        return f"{lab}::pooled_protocol"
    if lab in {"MATR", "HUST"}:
        sig = []
        for direction in ("charge_protocol", "discharge_protocol"):
            stages = metadata.get(direction) or []
            sched = []
            for st in stages:
                if not isinstance(st, dict):
                    continue
                vals = []
                for fld in _PROTOCOL_FIELDS:
                    v = st.get(fld)
                    vals.append(None if v is None else round(float(v), 4))
                sched.append(tuple(vals))
            sig.append(tuple(sched))
        digest = hashlib.sha256(repr(tuple(sig)).encode("utf-8")).hexdigest()[:8]
        return f"{lab}::{digest}"
    return f"{lab}::{stem}"


def make_4way_cv_splits(
    labs: np.ndarray,
    n_splits: int = 5,
    seed: int = FOLD_SEED,
) -> np.ndarray:
    """Create label-blind stratified 5-fold 4-way partitions:
    code 0=train (48%), 1=val_es (12%), 2=cal_cp (20%), 3=outer_test (20%).
    Uses exact disjoint 5-fold cyclic block assignment per lab so every fold guarantees
    exact 20% outer_test and 20% cal_cp (so SNL n=52 -> n_cal >= 10 >= 9 on every fold!).
    """
    n = len(labs)
    splits = np.zeros((n_splits, n), dtype=np.int8)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    fold_id = np.empty(n, dtype=np.int32)
    for f, (_, test_idx) in enumerate(skf.split(np.zeros(n), labs)):
        fold_id[test_idx] = f

    rng = np.random.default_rng(seed + 7919)
    for f in range(n_splits):
        outer_mask = fold_id == f
        cal_fold = (f + 1) % n_splits
        cal_mask = fold_id == cal_fold
        rem_mask = ~(outer_mask | cal_mask)
        # Split remaining 60% into train (48% total = 80% of rem) and val_es (12% total = 20% of rem)
        # stratified by lab
        val_mask = np.zeros(n, dtype=bool)
        for lab_val in np.unique(labs):
            idx = np.where(rem_mask & (labs == lab_val))[0]
            perm = rng.permutation(idx)
            n_val = max(1, int(round(0.20 * len(perm))))
            val_mask[perm[:n_val]] = True
        train_mask = rem_mask & (~val_mask)

        splits[f, train_mask] = 0
        splits[f, val_mask] = 1
        splits[f, cal_mask] = 2
        splits[f, outer_mask] = 3
    return splits


def make_4way_group_splits(
    labs: np.ndarray,
    groups: np.ndarray,
    eligible_mask: np.ndarray,
    n_splits: int = 5,
    seed: int = FOLD_SEED,
) -> np.ndarray:
    """Create strict Protocol/Replicate-Disjoint 5-fold 4-way splits on multi-group labs.
    Ineligible cells get -1; eligible cells get 0=train, 1=val_es, 2=cal_cp, 3=outer_test.
    """
    n = len(labs)
    splits = np.full((n_splits, n), -1, dtype=np.int8)
    elig_idx = np.where(eligible_mask)[0]
    e_labs = labs[elig_idx]
    e_groups = groups[elig_idx]

    # Deterministic 100% label-blind per-lab size-balanced LPT 5-fold group assignment:
    # guarantees zero group leakage AND balanced per-lab calibration counts (n_cal >= 10 >= 9 everywhere!).
    rng_g = np.random.default_rng(seed + 13)
    fold_id = np.empty(len(elig_idx), dtype=np.int32)
    for lab_val in sorted(np.unique(e_labs).tolist()):
        lab_mask = e_labs == lab_val
        uniq_g = sorted(np.unique(e_groups[lab_mask]).tolist())
        # Random tie-break permutation before descending-size LPT sort (strictly label-blind!)
        tie_order = {g: float(r) for g, r in zip(uniq_g, rng_g.random(len(uniq_g)))}
        g_sizes = {g: int(np.sum((e_groups == g) & lab_mask)) for g in uniq_g}
        uniq_g.sort(key=lambda g: (-g_sizes[g], tie_order[g]))
        fold_loads = [0] * n_splits
        fold_perm = rng_g.permutation(n_splits).tolist()
        for g in uniq_g:
            best_f = min(fold_perm, key=lambda f_i: (fold_loads[f_i], fold_perm.index(f_i)))
            fold_id[lab_mask & (e_groups == g)] = best_f
            fold_loads[best_f] += g_sizes[g]

    rng = np.random.default_rng(seed + 104729)
    for f in range(n_splits):
        outer_f = fold_id == f
        cal_f = fold_id == ((f + 1) % n_splits)
        rem_f = ~(outer_f | cal_f)
        # Group-disjoint val_es (~20% of remaining groups, stratified by lab)
        val_f = np.zeros(len(elig_idx), dtype=bool)
        for lab_val in np.unique(e_labs):
            rem_lab_groups = np.unique(e_groups[rem_f & (e_labs == lab_val)])
            perm_g = rng.permutation(rem_lab_groups)
            n_val_g = max(1, int(round(0.20 * len(perm_g))))
            chosen = set(perm_g[:n_val_g].tolist())
            for k in np.where(rem_f & (e_labs == lab_val))[0]:
                if e_groups[k] in chosen:
                    val_f[k] = True
        train_f = rem_f & (~val_f)

        splits[f, elig_idx[train_f]] = 0
        splits[f, elig_idx[val_f]] = 1
        splits[f, elig_idx[cal_f]] = 2
        splits[f, elig_idx[outer_f]] = 3
    return splits
