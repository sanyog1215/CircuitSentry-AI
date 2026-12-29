"""Build deterministic, leakage-aware evaluation splits for VisA PCB1-PCB4.

Reads the immutable Phase 1A manifest and official 1cls split without modifying
raw images, masks, or the official split file. Produces four logical partitions
(train_core, val_normal, dev_validation, final_test) plus an explicit
excluded_near_duplicates manifest and JSON summary.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

LOGGER = logging.getLogger("circuitsentry.build_visa_evaluation_splits")

CATEGORIES = ["pcb1", "pcb2", "pcb3", "pcb4"]

# Confirmed sequential near-duplicate groups verified at native resolution in Phase 1C.
# ND-PCB1-CROSS-01 spans official train (0188.JPG) and test (0187.JPG).
NEAR_DUPLICATE_GROUPS: dict[str, dict[str, Any]] = {
    "ND-PCB1-CROSS-01": {
        "category": "pcb1",
        "scope": "cross_split_train_test",
        "members": [
            "data/raw/visa/extracted/pcb1/Data/Images/Normal/0188.JPG",
            "data/raw/visa/extracted/pcb1/Data/Images/Normal/0187.JPG",
        ],
        "exclude_from_clean_final_test": [
            "data/raw/visa/extracted/pcb1/Data/Images/Normal/0187.JPG",
        ],
        "evidence": "Full-res RGB SSIM=0.8565, PSNR=29.47 dB, MAD=6.61 (128x128 SSIM=0.9849).",
    },
    "ND-PCB1-TRAIN-01": {
        "category": "pcb1",
        "scope": "within_train",
        "members": [
            "data/raw/visa/extracted/pcb1/Data/Images/Normal/0042.JPG",
            "data/raw/visa/extracted/pcb1/Data/Images/Normal/0043.JPG",
        ],
        "exclude_from_clean_final_test": [],
        "evidence": "Full-res RGB SSIM=0.7747, PSNR=27.37 dB, MAD=7.82 (128x128 SSIM=0.9813).",
    },
    "ND-PCB2-TRAIN-01": {
        "category": "pcb2",
        "scope": "within_train",
        "members": [
            "data/raw/visa/extracted/pcb2/Data/Images/Normal/0442.JPG",
            "data/raw/visa/extracted/pcb2/Data/Images/Normal/0443.JPG",
        ],
        "exclude_from_clean_final_test": [],
        "evidence": "Full-res RGB SSIM=0.7251, PSNR=27.05 dB, MAD=7.76.",
    },
    "ND-PCB4-TRAIN-01": {
        "category": "pcb4",
        "scope": "within_train",
        "members": [
            "data/raw/visa/extracted/pcb4/Data/Images/Normal/0765.JPG",
            "data/raw/visa/extracted/pcb4/Data/Images/Normal/0766.JPG",
            "data/raw/visa/extracted/pcb4/Data/Images/Normal/0767.JPG",
        ],
        "exclude_from_clean_final_test": [],
        "evidence": "Full-res RGB SSIM=0.7881-0.8209, PSNR=28.07-29.75 dB, MAD=6.07-7.82.",
    },
}

OUTPUT_COLUMNS = [
    "category",
    "filename",
    "relative_image_path",
    "relative_mask_path",
    "image_label",
    "official_source_split",
    "derived_partition",
    "defect_labels",
    "near_duplicate_group_id",
]


def resolve_project_root() -> Path:
    """Resolve repository root relative to this script."""
    return Path(__file__).resolve().parent.parent


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def build_group_lookup() -> tuple[dict[str, str], set[str]]:
    """Map image paths to near-duplicate group IDs and identify excluded test paths."""
    path_to_group: dict[str, str] = {}
    excluded_paths: set[str] = set()
    for gid, info in NEAR_DUPLICATE_GROUPS.items():
        for m in info["members"]:
            if m in path_to_group:
                raise ValueError(f"Duplicate near-duplicate group membership for {m}")
            path_to_group[m] = gid
        for ex in info["exclude_from_clean_final_test"]:
            excluded_paths.add(ex)
    return path_to_group, excluded_paths


def split_train_normal_grouped(
    sub_df: pd.DataFrame,
    val_fraction: float,
    rng: np.random.Generator,
    force_train_core_paths: set[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Partition official normal training rows into train_core and val_normal without splitting groups."""
    groups: dict[str, list[int]] = collections.defaultdict(list)
    for idx, row in sub_df.iterrows():
        gid = row["near_duplicate_group_id"] or row["relative_image_path"]
        groups[gid].append(idx)

    # Keep cross-split partner (e.g. pcb1/0188.JPG) explicitly in train_core
    forced_gids = {
        (sub_df.loc[idx, "near_duplicate_group_id"] or sub_df.loc[idx, "relative_image_path"])
        for idx, row in sub_df.iterrows()
        if row["relative_image_path"] in force_train_core_paths
    }

    flexible_gids = sorted(g for g in groups if g not in forced_gids)
    perm = rng.permutation(len(flexible_gids))
    shuffled_gids = [flexible_gids[i] for i in perm]

    target_val = int(round(len(sub_df) * val_fraction))
    val_indices: list[int] = []
    train_indices: list[int] = []

    for gid in sorted(forced_gids):
        train_indices.extend(groups[gid])

    for gid in shuffled_gids:
        members = groups[gid]
        if len(val_indices) + len(members) <= target_val:
            val_indices.extend(members)
        else:
            train_indices.extend(members)

    return sub_df.loc[train_indices].copy(), sub_df.loc[val_indices].copy()


def iterative_multilabel_anomaly_split(
    anom_df: pd.DataFrame,
    dev_count: int,
    rng: np.random.Generator,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split anomalous images deterministically into dev_validation and final_test preserving multi-label defect coverage."""
    if dev_count <= 0 or dev_count >= len(anom_df):
        raise ValueError(f"Invalid dev_count={dev_count} for {len(anom_df)} anomalies")

    rows = anom_df.reset_index()
    n_total = len(rows)
    dev_ratio = dev_count / n_total

    # Parse multi-label tokens
    row_labels: list[set[str]] = []
    all_labels: set[str] = set()
    for lbl_str in rows["defect_labels"]:
        toks = {t.strip().lower() for t in str(lbl_str).split(",") if t.strip()}
        row_labels.append(toks)
        all_labels.update(toks)

    # Track desired vs remaining per label
    total_per_label = {lbl: sum(1 for s in row_labels if lbl in s) for lbl in sorted(all_labels)}
    desired_dev = {lbl: total_per_label[lbl] * dev_ratio for lbl in sorted(all_labels)}
    desired_final = {lbl: total_per_label[lbl] - desired_dev[lbl] for lbl in sorted(all_labels)}

    unassigned = set(range(n_total))
    dev_slots = dev_count
    final_slots = n_total - dev_count
    dev_pos: list[int] = []
    final_pos: list[int] = []

    while unassigned:
        # Find active label with fewest remaining unassigned examples
        rem_counts = {
            lbl: sum(1 for i in unassigned if lbl in row_labels[i])
            for lbl in all_labels
        }
        active = [(cnt, lbl) for lbl, cnt in rem_counts.items() if cnt > 0]
        if not active:
            break
        active.sort()
        _, target_lbl = active[0]

        candidates = sorted(i for i in unassigned if target_lbl in row_labels[i])
        # Deterministic tie-breaking via random permutation order
        order = rng.permutation(len(candidates))
        for k in order:
            idx_i = candidates[k]
            if dev_slots == 0:
                assign_dev = False
            elif final_slots == 0:
                assign_dev = True
            else:
                # Choose partition with larger remaining desired quota for target_lbl
                # (plus slight preference for multi-label saturation balance)
                d_need = desired_dev[target_lbl]
                f_need = desired_final[target_lbl]
                if abs(d_need - f_need) > 1e-9:
                    assign_dev = d_need > f_need
                else:
                    assign_dev = (dev_slots / (dev_slots + final_slots)) >= 0.5

            if assign_dev:
                dev_pos.append(idx_i)
                dev_slots -= 1
                for lbl in row_labels[idx_i]:
                    desired_dev[lbl] -= 1.0
            else:
                final_pos.append(idx_i)
                final_slots -= 1
                for lbl in row_labels[idx_i]:
                    desired_final[lbl] -= 1.0

            unassigned.remove(idx_i)
            break

    dev_orig_idx = rows.loc[dev_pos, "index"].tolist()
    final_orig_idx = rows.loc[final_pos, "index"].tolist()
    return anom_df.loc[dev_orig_idx].copy(), anom_df.loc[final_orig_idx].copy()


def count_defect_tokens(df: pd.DataFrame) -> dict[str, int]:
    """Count occurrences of each individual defect label token."""
    counter: collections.Counter[str] = collections.Counter()
    for lbl in df["defect_labels"]:
        if lbl == "normal":
            continue
        for tok in str(lbl).split(","):
            t = tok.strip().lower()
            if t:
                counter[t] += 1
    return dict(sorted(counter.items()))


def build_splits(
    project_root: Path,
    manifest_rel: Path,
    official_split_rel: Path,
    out_dir_rel: Path,
    seed: int = 42,
    val_normal_fraction: float = 0.15,
    dev_normal_per_cat: int = 20,
    dev_anomaly_per_cat: int = 20,
) -> dict[str, Any]:
    """Generate and validate all derived split CSVs and summary JSON."""
    manifest_path = project_root / manifest_rel
    official_split_path = project_root / official_split_rel
    out_dir = project_root / out_dir_rel
    out_dir.mkdir(parents=True, exist_ok=True)

    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")
    if not official_split_path.is_file():
        raise FileNotFoundError(f"Official split not found: {official_split_path}")

    manifest_df = pd.read_csv(manifest_path, keep_default_na=False)
    official_df = pd.read_csv(official_split_path, keep_default_na=False)
    if len(manifest_df) != len(official_df):
        raise ValueError(f"Row count mismatch: manifest={len(manifest_df)} vs official_split={len(official_df)}")

    path_to_group, excluded_paths = build_group_lookup()
    force_train_core_paths = {
        m
        for info in NEAR_DUPLICATE_GROUPS.values()
        if info["scope"] == "cross_split_train_test"
        for m in info["members"]
        if m not in excluded_paths
    }

    base_df = pd.DataFrame(
        {
            "category": manifest_df["category"],
            "filename": manifest_df["filename"],
            "relative_image_path": manifest_df["relative_source_path"],
            "relative_mask_path": manifest_df["relative_mask_path"],
            "image_label": manifest_df["image_label"],
            "official_source_split": manifest_df["official_split"],
            "derived_partition": "",
            "defect_labels": manifest_df["annotation_label"],
            "near_duplicate_group_id": manifest_df["relative_source_path"].map(lambda p: path_to_group.get(p, "")),
        }
    )

    rng = np.random.default_rng(seed)

    train_core_parts: list[pd.DataFrame] = []
    val_normal_parts: list[pd.DataFrame] = []
    dev_val_parts: list[pd.DataFrame] = []
    final_test_parts: list[pd.DataFrame] = []
    excluded_parts: list[pd.DataFrame] = []

    defect_report: dict[str, Any] = {}

    for cat in CATEGORIES:
        cat_df = base_df[base_df["category"] == cat].sort_values("relative_image_path").copy()

        # 1. Official train -> train_core + val_normal
        train_norm = cat_df[(cat_df["official_source_split"] == "train") & (cat_df["image_label"] == "normal")]
        tc_df, vn_df = split_train_normal_grouped(train_norm, val_normal_fraction, rng, force_train_core_paths)
        tc_df["derived_partition"] = "train_core"
        vn_df["derived_partition"] = "val_normal"
        train_core_parts.append(tc_df)
        val_normal_parts.append(vn_df)

        # 2. Official test normal -> exclude cross-split near-duplicate, then sample dev_normal & final_test normal
        test_norm = cat_df[(cat_df["official_source_split"] == "test") & (cat_df["image_label"] == "normal")]
        excl_df = test_norm[test_norm["relative_image_path"].isin(excluded_paths)].copy()
        if not excl_df.empty:
            excl_df["derived_partition"] = "excluded_near_duplicate"
            excluded_parts.append(excl_df)

        clean_test_norm = test_norm[~test_norm["relative_image_path"].isin(excluded_paths)].copy()
        norm_perm = rng.permutation(len(clean_test_norm))
        dev_norm_df = clean_test_norm.iloc[norm_perm[:dev_normal_per_cat]].copy()
        fin_norm_df = clean_test_norm.iloc[norm_perm[dev_normal_per_cat:]].copy()

        # 3. Official test anomaly -> stratified multi-label split into dev_validation & final_test
        test_anom = cat_df[(cat_df["official_source_split"] == "test") & (cat_df["image_label"] == "anomaly")]
        dev_anom_df, fin_anom_df = iterative_multilabel_anomaly_split(test_anom, dev_anomaly_per_cat, rng)

        dev_cat = pd.concat([dev_norm_df, dev_anom_df], ignore_index=True)
        dev_cat["derived_partition"] = "dev_validation"
        fin_cat = pd.concat([fin_norm_df, fin_anom_df], ignore_index=True)
        fin_cat["derived_partition"] = "final_test"

        dev_val_parts.append(dev_cat)
        final_test_parts.append(fin_cat)

        defect_report[cat] = {
            "total_anomaly_defect_tokens": count_defect_tokens(test_anom),
            "dev_validation_defect_tokens": count_defect_tokens(dev_anom_df),
            "final_test_defect_tokens": count_defect_tokens(fin_anom_df),
            "dev_multilabel_count": int(dev_anom_df["defect_labels"].str.contains(",").sum()),
            "final_multilabel_count": int(fin_anom_df["defect_labels"].str.contains(",").sum()),
        }

    train_core_df = pd.concat(train_core_parts, ignore_index=True).sort_values(["category", "relative_image_path"])[OUTPUT_COLUMNS]
    val_normal_df = pd.concat(val_normal_parts, ignore_index=True).sort_values(["category", "relative_image_path"])[OUTPUT_COLUMNS]
    dev_val_df = pd.concat(dev_val_parts, ignore_index=True).sort_values(["category", "image_label", "relative_image_path"])[OUTPUT_COLUMNS]
    final_test_df = pd.concat(final_test_parts, ignore_index=True).sort_values(["category", "image_label", "relative_image_path"])[OUTPUT_COLUMNS]
    excluded_df = (
        pd.concat(excluded_parts, ignore_index=True).sort_values(["category", "relative_image_path"])[OUTPUT_COLUMNS]
        if excluded_parts
        else pd.DataFrame(columns=OUTPUT_COLUMNS)
    )

    # Save CSVs
    outputs = {
        "train_core.csv": train_core_df,
        "val_normal.csv": val_normal_df,
        "dev_validation.csv": dev_val_df,
        "final_test.csv": final_test_df,
        "excluded_near_duplicates.csv": excluded_df,
    }
    for fname, out_df in outputs.items():
        out_df.to_csv(out_dir / fname, index=False)

    # Disjointness & integrity verification
    all_parts = pd.concat(list(outputs.values()), ignore_index=True)
    if len(all_parts) != len(manifest_df):
        raise RuntimeError(f"Partition sum mismatch: {len(all_parts)} != {len(manifest_df)}")
    if all_parts["relative_image_path"].duplicated().any():
        raise RuntimeError("Duplicate image detected across derived partitions!")

    # Build summary JSON
    partition_counts = {}
    for cat in CATEGORIES:
        partition_counts[cat] = {
            "train_core_normal": int(len(train_core_df[train_core_df["category"] == cat])),
            "val_normal_normal": int(len(val_normal_df[val_normal_df["category"] == cat])),
            "dev_validation_normal": int(len(dev_val_df[(dev_val_df["category"] == cat) & (dev_val_df["image_label"] == "normal")])),
            "dev_validation_anomaly": int(len(dev_val_df[(dev_val_df["category"] == cat) & (dev_val_df["image_label"] == "anomaly")])),
            "final_test_normal": int(len(final_test_df[(final_test_df["category"] == cat) & (final_test_df["image_label"] == "normal")])),
            "final_test_anomaly": int(len(final_test_df[(final_test_df["category"] == cat) & (final_test_df["image_label"] == "anomaly")])),
            "excluded_near_duplicate": int(len(excluded_df[excluded_df["category"] == cat])),
        }

    summary = {
        "seed": seed,
        "val_normal_fraction": val_normal_fraction,
        "dev_normal_per_cat": dev_normal_per_cat,
        "dev_anomaly_per_cat": dev_anomaly_per_cat,
        "source_manifest": manifest_rel.as_posix(),
        "source_manifest_sha256": sha256_file(manifest_path),
        "official_split_file": official_split_rel.as_posix(),
        "official_split_sha256": sha256_file(official_split_path),
        "totals": {
            "train_core": int(len(train_core_df)),
            "val_normal": int(len(val_normal_df)),
            "dev_validation": int(len(dev_val_df)),
            "final_test": int(len(final_test_df)),
            "excluded_near_duplicates": int(len(excluded_df)),
            "grand_total": int(len(all_parts)),
        },
        "partition_counts_by_category": partition_counts,
        "defect_class_representation": defect_report,
        "near_duplicate_groups": NEAR_DUPLICATE_GROUPS,
    }

    with open(out_dir / "split_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    LOGGER.info("Generated Phase 1C derived splits in %s", out_dir)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Build leakage-aware VisA PCB1-PCB4 evaluation splits.")
    parser.add_argument("--manifest", type=Path, default=Path("data/manifests/visa_pcb_manifest.csv"))
    parser.add_argument("--official-split", type=Path, default=Path("data/splits/pcb_1cls.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/splits/derived/phase_1c"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    summary = build_splits(
        project_root=resolve_project_root(),
        manifest_rel=args.manifest,
        official_split_rel=args.official_split,
        out_dir_rel=args.output_dir,
        seed=args.seed,
    )
    print(json.dumps(summary["totals"], indent=2))


if __name__ == "__main__":
    main()
