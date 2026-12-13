"""Audit the released splits and display frozen 20-cycle results from summary JSON."""
import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path

REFERENCE = Path(__file__).resolve().parents[1] / "manifests"
GROUP = {"MATR", "Tongji", "HUST", "SNL", "ZN-coin"}
INTERNAL = GROUP | {"Stanford_2", "SDU"}
EXTERNAL = {"NA-ion", "CALB", "XJTU", "MICH", "CALCE", "HNEI"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    index = {row["cell_id"]: row for row in rows}
    require(len(rows) == len(index) == 961 and all(index), f"{path} needs 961 unique cell IDs")
    return index


def check_splits(folder, reference=None):
    cells = read_csv(folder / "cell_manifest_961.csv")
    splits = read_csv(folder / "split_manifest_961.csv")
    require(cells.keys() == splits.keys(), "Cell IDs differ between the two CSV files")
    require({r["dataset"] for r in cells.values()} == INTERNAL | EXTERNAL, "Unexpected datasets")
    groups, counts, roles = {}, Counter(), Counter()
    for cid, row in splits.items():
        for field in ("dataset", "cohort", "protocol_group"):
            require(row[field] and row[field] == cells[cid][field], f"{cid} inconsistent {field}")
        lab, group = row["dataset"], row["protocol_group"]
        external = lab in EXTERNAL
        require(row["cohort"] == ("External" if external else "Internal"), f"{cid} wrong cohort")
        counts[row["cohort"]] += 1
        for key, eligible in (("cv", INTERNAL), ("grp", GROUP)):
            seq = [row[f"{key}_f{f}"] for f in range(5)]
            if lab not in eligible:
                expected = "external_test" if external else "excluded"
                require(seq == [expected] * 5, f"{cid} incorrect {key} holdout")
                continue
            require(set(seq) <= {"train", "val_es", "cal_cp", "outer_test"}
                    and seq.count("outer_test") == seq.count("cal_cp") == 1
                    and seq[(seq.index("cal_cp") + 1) % 5] == "outer_test",
                    f"{cid} invalid {key} rotation {seq}")
            if key == "grp":
                counts["grouped"] += 1
                require(groups.setdefault(group, seq) == seq, f"{group} spans roles within a fold")
            for fold, role in enumerate(seq):
                roles[key, fold, lab, role] += 1
    require(counts == {"Internal": 778, "External": 183, "grouped": 527}
            and len(groups) == 234, f"Unexpected totals {dict(counts)}, {len(groups)} groups")
    for key, labs in (("cv", INTERNAL), ("grp", GROUP)):
        for fold in range(5):
            for lab in labs:
                for role in ("train", "val_es", "cal_cp", "outer_test"):
                    require(roles[key, fold, lab, role] >= (10 if role == "cal_cp" else 1),
                            f"{key} fold {fold} has too few {lab} cells in {role}")
    if reference is not None:
        require(reference.keys() == splits.keys(), "Cell IDs differ from the release")
        expected = read_csv(REFERENCE / "cell_manifest_961.csv")
        for cid, row in cells.items():
            for key in ("eol_cycle", "n_recorded_cycles", "eol_threshold_pct"):
                require(row[key] == expected[cid][key], f"{cid} differs in {key}")
        for cid, row in splits.items():
            require(row == reference[cid], f"{cid} split or metadata differs from the release")
    return splits


def metrics(folder):
    data = json.loads((folder / "stage6_revision_experiments.json").read_text(encoding="utf-8"))
    table = {}
    for label, key in (("CV", "cv_7lab"), ("Group-CV", "group_5lab")):
        reg = data[key]
        fq = reg["x04_x05_fittedq_frozen20_calibrators"]["anytime_valid_cp"]
        fixed = reg["x05_fixed_ens_dedicated_vs_shared_cp"]["K20_dedicated_cp"]
        pair = reg["x08_paired_bootstrap_95ci"]["fq20_frozen_vs_fixed_ens_K20"]
        saved = reg["x10_channel_hours_vs_cycles"]["equal_mae_hour_savings_vs_ens_pct"]
        row = (fq["mean_cycles"], fq["logL_mae"], fixed["logL_mae"], pair["p_value"], fq["joint_picp90_pct"], saved)
        require(all(map(math.isfinite, row)), f"Nonfinite {label} result in {folder}")
        table[label] = row
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, help="Compare regenerated files to the release")
    parser.add_argument("--check-splits-only", action="store_true", help="Skip Stage 6 JSON files")
    args = parser.parse_args()
    reference = check_splits(REFERENCE)
    print("[PASS] 961 cells (778 internal, 183 external), 527 Group-CV cells in 234 groups, 5 folds.")
    if args.results_dir:
        check_splits(args.results_dir, reference)
        print("[PASS] Regenerated cell IDs, life labels, record lengths and fold roles match the release.")
    if args.check_splits_only:
        return
    baseline = metrics(REFERENCE)
    current = metrics(args.results_dir) if args.results_dir else None
    print("Frozen 20-cycle budget | log-life MAE | paired bootstrap | joint grid CP | equal-MAE hours")
    print("Source      Regime        Cycles  FittedQ  Fixed K20       p       Coverage %    Hours saved %")
    widths = (8, 9, 11, 10, 12, 15)
    places = (2, 4, 4, 6, 2, 1)

    def display(name, regime, values):
        formats = ["+.6f" if name == "Delta" else f".{p}f" for p in places]
        numbers = [format(x, form).rjust(w) for x, form, w in zip(values, formats, widths)]
        print(f"{name:<11} {regime:<10} " + " ".join(numbers))

    for regime, ref in baseline.items():
        display("Reference", regime, ref)
        if current:
            run = current[regime]
            display("Rerun", regime, run)
            display("Delta", regime, [a - b for a, b in zip(run, ref)])
    if current:
        print("Delta = rerun minus reference. Differences in percentages are percentage points.")
    print("Values read from summary JSON. This check does not train models or recompute predictions.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, KeyError, TypeError, ValueError, csv.Error) as exc:
        raise SystemExit(f"[FAIL] {exc}") from None

