"""Integration tests validating Phase 1C leakage-aware VisA PCB1-PCB4 splits."""

from __future__ import annotations

import collections
import hashlib
import json
from pathlib import Path

import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OFFICIAL_SOURCE_SPLIT = PROJECT_ROOT / "data" / "splits" / "source" / "1cls.csv"
OFFICIAL_PCB_SPLIT = PROJECT_ROOT / "data" / "splits" / "pcb_1cls.csv"
DERIVED_DIR = PROJECT_ROOT / "data" / "splits" / "derived" / "phase_1c"
RAW_VISA_DIR = PROJECT_ROOT / "data" / "raw" / "visa" / "extracted"
NON_HOLDOUT_PARTITIONS = ("train_core", "val_normal", "dev_validation")

EXPECTED_SOURCE_1CLS_SHA256 = "a48557e6033318cb90556f706196bc9d247a776a23ea51aecee5a80dd0332995"
EXPECTED_PCB_1CLS_SHA256 = "8e5bc230f7108577d57a7c4aa8ab34e6684232a3c5a05eaf3e4739fb6dca6016"
CATEGORIES = ("pcb1", "pcb2", "pcb3", "pcb4")

PARTITION_FILES = {
    "train_core": DERIVED_DIR / "train_core.csv",
    "val_normal": DERIVED_DIR / "val_normal.csv",
    "dev_validation": DERIVED_DIR / "dev_validation.csv",
    "final_test": DERIVED_DIR / "final_test.csv",
    "excluded_near_duplicates": DERIVED_DIR / "excluded_near_duplicates.csv",
}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


@pytest.fixture(scope="module")
def loaded_splits() -> tuple[dict[str, pd.DataFrame], dict]:
    dfs = {name: pd.read_csv(path, keep_default_na=False) for name, path in PARTITION_FILES.items()}
    summary = json.loads((DERIVED_DIR / "split_summary.json").read_text(encoding="utf-8"))
    return dfs, summary


@pytest.mark.integration
def test_official_split_checksums_unchanged() -> None:
    """Verify original 1cls.csv and filtered pcb_1cls.csv SHA-256 digests are untouched."""
    assert _sha256(OFFICIAL_SOURCE_SPLIT) == EXPECTED_SOURCE_1CLS_SHA256
    assert _sha256(OFFICIAL_PCB_SPLIT) == EXPECTED_PCB_1CLS_SHA256


@pytest.mark.integration
def test_all_derived_paths_relative(loaded_splits: tuple[dict[str, pd.DataFrame], dict]) -> None:
    """Verify every derived image and mask reference is valid and relative without requiring raw files."""
    dfs, _ = loaded_splits
    for part_name, df in dfs.items():
        for _, row in df.iterrows():
            img_rel = row["relative_image_path"]
            assert img_rel, f"Empty image path in {part_name}"
            assert not (":" in img_rel or img_rel.startswith("/") or img_rel.startswith("\\")), (
                f"Non-relative image path in {part_name}: {img_rel}"
            )

            mask_rel = row["relative_mask_path"]
            if row["image_label"] == "anomaly":
                assert mask_rel, f"Missing mask path for anomaly in {part_name}: {img_rel}"
                assert not (":" in mask_rel or mask_rel.startswith("/") or mask_rel.startswith("\\")), (
                    f"Non-relative mask path in {part_name}: {mask_rel}"
                )
            else:
                assert mask_rel == "", f"Unexpected mask on normal image in {part_name}: {mask_rel}"


@pytest.mark.integration
@pytest.mark.skipif(not RAW_VISA_DIR.is_dir(), reason="Raw VisA dataset directory not present locally.")
def test_non_holdout_raw_files_exist_when_dataset_present(
    loaded_splits: tuple[dict[str, pd.DataFrame], dict],
) -> None:
    """Verify physical image and mask files exist for non-holdout partitions when local raw VisA is installed."""
    dfs, _ = loaded_splits
    for part_name in NON_HOLDOUT_PARTITIONS:
        df = dfs[part_name]
        for _, row in df.iterrows():
            img_rel = row["relative_image_path"]
            assert (PROJECT_ROOT / img_rel).is_file(), f"Missing image in {part_name}: {img_rel}"

            mask_rel = row["relative_mask_path"]
            if row["image_label"] == "anomaly":
                assert (PROJECT_ROOT / mask_rel).is_file(), f"Missing mask in {part_name}: {mask_rel}"


@pytest.mark.integration
def test_partitions_disjoint_and_complete(loaded_splits: tuple[dict[str, pd.DataFrame], dict]) -> None:
    """Verify no image appears in multiple partitions and union matches all 4,416 PCB rows."""
    dfs, _ = loaded_splits
    combined = pd.concat(list(dfs.values()), ignore_index=True)
    assert len(combined) == 4416
    assert not combined["relative_image_path"].duplicated().any()

    official_df = pd.read_csv(OFFICIAL_PCB_SPLIT, keep_default_na=False)
    official_paths = {"data/raw/visa/extracted/" + p for p in official_df["image"]}
    assert set(combined["relative_image_path"]) == official_paths


@pytest.mark.integration
def test_near_duplicate_groups_not_split(loaded_splits: tuple[dict[str, pd.DataFrame], dict]) -> None:
    """Verify confirmed within-train near-duplicate groups stay in one partition and cross-split pair is isolated."""
    dfs, summary = loaded_splits
    combined = pd.concat(list(dfs.values()), ignore_index=True)
    path_to_part = dict(zip(combined["relative_image_path"], combined["derived_partition"]))

    for gid, info in summary["near_duplicate_groups"].items():
        if info["scope"] == "within_train":
            parts = {path_to_part[m] for m in info["members"]}
            assert len(parts) == 1, f"Near-duplicate group {gid} split across {parts}"
            assert next(iter(parts)) in {"train_core", "val_normal"}
        elif info["scope"] == "cross_split_train_test":
            assert path_to_part["data/raw/visa/extracted/pcb1/Data/Images/Normal/0188.JPG"] == "train_core"
            assert path_to_part["data/raw/visa/extracted/pcb1/Data/Images/Normal/0187.JPG"] == "excluded_near_duplicate"


@pytest.mark.integration
def test_train_core_and_val_normal_are_normal_only(loaded_splits: tuple[dict[str, pd.DataFrame], dict]) -> None:
    """Verify train_core and val_normal contain strictly normal images from official train."""
    dfs, _ = loaded_splits
    for part in ("train_core", "val_normal"):
        df = dfs[part]
        assert set(df["image_label"]) == {"normal"}
        assert set(df["official_source_split"]) == {"train"}
        assert set(df["category"]) == set(CATEGORIES)


@pytest.mark.integration
def test_dev_and_final_labels_categories_and_defect_coverage(
    loaded_splits: tuple[dict[str, pd.DataFrame], dict],
) -> None:
    """Verify dev_validation and final_test contain all categories, valid labels, and full defect-class coverage."""
    dfs, summary = loaded_splits
    for part in ("dev_validation", "final_test"):
        df = dfs[part]
        assert set(df["category"]) == set(CATEGORIES)
        assert set(df["image_label"]) == {"normal", "anomaly"}
        assert set(df["official_source_split"]) == {"test"}

    for cat in CATEGORIES:
        dev_anom = dfs["dev_validation"][
            (dfs["dev_validation"]["category"] == cat) & (dfs["dev_validation"]["image_label"] == "anomaly")
        ]
        fin_anom = dfs["final_test"][
            (dfs["final_test"]["category"] == cat) & (dfs["final_test"]["image_label"] == "anomaly")
        ]
        assert len(dev_anom) == 20
        assert len(fin_anom) == 80

        def _toks(frame: pd.DataFrame) -> dict[str, int]:
            c: collections.Counter[str] = collections.Counter()
            for lbl in frame["defect_labels"]:
                for t in str(lbl).split(","):
                    if t.strip():
                        c[t.strip().lower()] += 1
            return dict(sorted(c.items()))

        dev_toks = _toks(dev_anom)
        fin_toks = _toks(fin_anom)
        rep = summary["defect_class_representation"][cat]
        assert dev_toks == rep["dev_validation_defect_tokens"]
        assert fin_toks == rep["final_test_defect_tokens"]
        assert set(dev_toks.keys()) == set(rep["total_anomaly_defect_tokens"].keys())
        assert set(fin_toks.keys()) == set(rep["total_anomaly_defect_tokens"].keys())


@pytest.mark.integration
def test_excluded_cross_split_duplicate_preserved_in_official_data(
    loaded_splits: tuple[dict[str, pd.DataFrame], dict],
) -> None:
    """Verify pcb1/0187.JPG is excluded from final_test but preserved in official data and excluded manifest."""
    dfs, _ = loaded_splits
    dup_rel = "data/raw/visa/extracted/pcb1/Data/Images/Normal/0187.JPG"
    assert dup_rel not in set(dfs["final_test"]["relative_image_path"])
    assert dup_rel not in set(dfs["dev_validation"]["relative_image_path"])
    assert dup_rel in set(dfs["excluded_near_duplicates"]["relative_image_path"])

    official_df = pd.read_csv(OFFICIAL_PCB_SPLIT, keep_default_na=False)
    assert "pcb1/Data/Images/Normal/0187.JPG" in set(official_df["image"])
