"""Check local BatteryLife v11 candidates against Zenodo and the study manifests.

Only JSON labels and ZIP member names are interpreted. No pickle is loaded.
These MD5s identify the public files, not the original experiment's download.
"""
import argparse
import csv
import hashlib
import json
import os
import sys
from pathlib import Path
from zipfile import BadZipFile, ZipFile

ROOT = Path(__file__).resolve().parents[1]
MANIFESTS = ROOT / "manifests"
# Published checksums from https://zenodo.org/records/19688272 (v11).
MD5 = {
    "Life labels": "cd0cc01a7211972be45e8e38d86cdeca",
    "CALB": "2b1006e96e0ca42765a732060f964687",
    "CALCE": "f0f5f1436bc7182d7d5cda05423de8c7",
    "HNEI": "27d009bbb908f04e90ecd9a145d81b62",
    "HUST": "de6b6d1b0b20616fbb96c72f3231c082",
    "MATR": "83a1528858b9e1b7b6886757bb561669",
    "MICH": "cc34ea7ed8edc6419cb30757548ca3da",
    "NA-ion": "bf0a03ac84c74f87a02e203cfc1f9ebf",
    "SDU": "6d557d6e74e7b7cf13f54a9cedd7b38b",
    "SNL": "900a5bb283ffb0b3255da618118510b7",
    "Stanford_2": "3484565dc7c1dd2baa3df02352bbe8a5",
    "Tongji": "432b52d30d655c4c45c6fc6a414dd443",
    "XJTU": "ec68d223209b9ddac6c7f5592b2463cd",
    "ZN-coin": "d7e98ad70a077ac8f44d5ff045befc73",
}


def verified_path(folder, name):
    path = folder / (name + ".zip")
    digest = hashlib.md5(usedforsecurity=False)
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != MD5[name]:
        raise ValueError(f"{path.name} MD5 {digest.hexdigest()}, expected v11 {MD5[name]}")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels-only", action="store_true",
                        help="Check Life labels.zip and required ID/EOL pairs only")
    args = parser.parse_args()
    folder = Path(os.environ.get("BATTERY_RAW_ROOT") or ROOT / "data/raw/BatteryLife")
    cells = {lab: {} for lab in MD5 if lab != "Life labels"}
    with (MANIFESTS / "cell_manifest_961.csv").open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            lab, cid = row["dataset"], row["cell_id"]
            if cid in cells[lab]:
                raise ValueError(f"Duplicate cell in manifest: {lab}/{cid}")
            cells[lab][cid] = int(row["eol_cycle"])
    if sum(map(len, cells.values())) != 961:
        raise ValueError("Expected 961 study cells")

    labels = {}
    mismatches = []
    with ZipFile(verified_path(folder, "Life labels")) as z:
        for lab, expected in cells.items():
            data = json.loads(z.read(f"Life labels/{lab}_labels.json").decode("utf-8"))
            # Mirror load_label_map and the basename-first lookup in step1_build_cache.
            lookup = labels[lab] = {
                (k.replace("-#", "--") if lab == "Tongji" else k): int(round(v))
                for k, v in data.items() if isinstance(v, (int, float)) and v > 0
            }
            for cid, eol in expected.items():
                found = lookup.get(cid + ".pkl", lookup.get(cid))
                if found != eol or found <= 10:
                    mismatches.append(f"{lab}/{cid}: got {found}, expected {eol}")
    if mismatches:
        raise ValueError(f"{len(mismatches)} label mismatches. " + " | ".join(mismatches[:5]))
    print("[PASS] Life labels.zip v11 MD5 and 961 study ID/EOL pairs", flush=True)
    if args.labels_only:
        return

    audit = MANIFESTS / "stage5_x01_x02_provenance_audit.json"
    provenance = json.loads(audit.read_text(encoding="utf-8"))["per_dataset_provenance"]
    for lab, expected in cells.items():
        with ZipFile(verified_path(folder, lab)) as z:
            ids = [Path(n).stem for n in z.namelist() if n.endswith(".pkl")]
        lookup = labels[lab]
        labeled = {cid for cid in ids if lookup.get(cid + ".pkl", lookup.get(cid, 0)) > 10}
        counts = provenance[lab]
        if len(ids) != counts["raw_pkl_count"] or len(ids) != len(set(ids)):
            raise ValueError(f"{lab}: {len(ids)} .pkl members, {len(set(ids))} unique IDs, "
                             f"expected {counts['raw_pkl_count']}")
        if labeled != set(expected) or len(labeled) != counts["kept_count"]:
            raise ValueError(f"{lab}: found {len(labeled)} eligible cells, expected {counts['kept_count']}. "
                             f"Missing {sorted(expected.keys() - labeled)[:5]}, "
                             f"extra {sorted(labeled - expected.keys())[:5]}")
        print(f"[PASS] {lab}.zip v11 MD5, {len(ids)} records, {len(labeled)} study cells", flush=True)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, BadZipFile) as exc:
        sys.exit(f"[FAIL] {exc}\nCheck BATTERY_RAW_ROOT and the v11 record. "
                 "Keep historical inputs separate and investigate differences before training.")
