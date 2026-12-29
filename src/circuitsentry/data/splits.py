"""Leakage-aware dataset split loading and final_test access guard."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

ALLOWED_DEV_PARTITIONS = frozenset({"train_core", "val_normal", "dev_validation"})
BLOCKED_PARTITIONS = frozenset({"final_test", "excluded_near_duplicate", "excluded_near_duplicates"})
REGISTERED_FINAL_AUTH_TOKEN = "PHASE_3_REGISTERED_FINAL_BENCHMARK"


class FinalTestAccessError(ValueError):
    """Raised when an experiment attempts to load or access blocked evaluation splits."""


def assert_partition_allowed(partition_name: str) -> None:
    """Reject any attempt to access final_test or excluded partitions during development."""
    norm = partition_name.strip().lower()
    if norm in BLOCKED_PARTITIONS or "final_test" in norm:
        raise FinalTestAccessError(
            f"Access to partition '{partition_name}' is blocked during development phases."
        )
    if norm not in ALLOWED_DEV_PARTITIONS:
        raise ValueError(
            f"Unknown or disallowed partition '{partition_name}'. Allowed: {sorted(ALLOWED_DEV_PARTITIONS)}"
        )


def validate_no_final_test_rows(df: pd.DataFrame, expected_partition: str | None = None) -> None:
    """Verify a split DataFrame contains no final_test rows and satisfies partition invariants."""
    if "derived_partition" not in df.columns:
        raise ValueError("Split DataFrame missing required 'derived_partition' column.")

    present = set(df["derived_partition"].astype(str).str.strip().str.lower().unique())
    blocked_present = present & BLOCKED_PARTITIONS
    if blocked_present:
        raise FinalTestAccessError(
            f"Split DataFrame contains blocked partition(s): {sorted(blocked_present)}"
        )

    unexpected = present - ALLOWED_DEV_PARTITIONS
    if unexpected:
        raise ValueError(f"Unexpected derived_partition value(s): {sorted(unexpected)}")

    if expected_partition is not None:
        assert_partition_allowed(expected_partition)
        if present != {expected_partition}:
            raise ValueError(
                f"Expected only partition '{expected_partition}', found {sorted(present)}"
            )
        if expected_partition in {"train_core", "val_normal"}:
            labels = set(df["image_label"].astype(str).str.lower().unique())
            if labels != {"normal"}:
                raise ValueError(
                    f"Partition '{expected_partition}' must contain normal images only; found {sorted(labels)}"
                )


def load_dev_partition_csv(
    project_root: Path,
    split_dir_rel: Path,
    partition_name: str,
    categories: list[str] | None = None,
) -> pd.DataFrame:
    """Safely load an allowed development split CSV with strict final_test guard."""
    assert_partition_allowed(partition_name)
    csv_path = project_root / split_dir_rel / f"{partition_name}.csv"
    if "final_test" in csv_path.name.lower():
        raise FinalTestAccessError(f"Blocked file path: {csv_path}")
    if not csv_path.is_file():
        raise FileNotFoundError(f"Split CSV not found: {csv_path}")

    df = pd.read_csv(csv_path, keep_default_na=False)
    validate_no_final_test_rows(df, expected_partition=partition_name)

    if categories:
        cats_lower = {c.lower() for c in categories}
        df = df[df["category"].str.lower().isin(cats_lower)].copy()
        if df.empty:
            raise ValueError(f"No rows for categories {categories} in partition '{partition_name}'")

    return df.reset_index(drop=True)


def _load_authorized_reserved_csv(
    project_root: Path,
    split_dir_rel: Path,
    csv_filename: str,
    expected_partition: str,
    benchmark_authorization: str,
    categories: list[str] | None = None,
) -> pd.DataFrame:
    """Dedicated loader for registered final benchmark evaluation only."""
    if benchmark_authorization != REGISTERED_FINAL_AUTH_TOKEN:
        raise FinalTestAccessError(
            "Unauthorized access to reserved final_test split. Provide registered Phase 3 authorization."
        )
    csv_path = project_root / split_dir_rel / csv_filename
    if not csv_path.is_file():
        raise FileNotFoundError(f"Split CSV not found: {csv_path}")

    df = pd.read_csv(csv_path, keep_default_na=False)
    present = set(df["derived_partition"].astype(str).str.strip().str.lower().unique())
    if present != {expected_partition}:
        raise ValueError(f"Expected only partition '{expected_partition}' in {csv_filename}, found {sorted(present)}")

    if categories:
        cats_lower = {c.lower() for c in categories}
        df = df[df["category"].str.lower().isin(cats_lower)].copy()
        if df.empty:
            raise ValueError(f"No rows for categories {categories} in '{csv_filename}'")

    return df.reset_index(drop=True)


def load_registered_final_test_csv(
    project_root: Path,
    split_dir_rel: Path,
    benchmark_authorization: str,
    categories: list[str] | None = None,
) -> pd.DataFrame:
    """Load the reserved 641-image clean `final_test.csv` for registered Phase 3 benchmark."""
    return _load_authorized_reserved_csv(
        project_root=project_root,
        split_dir_rel=split_dir_rel,
        csv_filename="final_test.csv",
        expected_partition="final_test",
        benchmark_authorization=benchmark_authorization,
        categories=categories,
    )


def load_excluded_near_duplicate_csv(
    project_root: Path,
    split_dir_rel: Path,
    benchmark_authorization: str,
    categories: list[str] | None = None,
) -> pd.DataFrame:
    """Load `excluded_near_duplicates.csv` strictly for post-benchmark leakage sensitivity diagnostic."""
    return _load_authorized_reserved_csv(
        project_root=project_root,
        split_dir_rel=split_dir_rel,
        csv_filename="excluded_near_duplicates.csv",
        expected_partition="excluded_near_duplicate",
        benchmark_authorization=benchmark_authorization,
        categories=categories,
    )
