"""Tests verifying Phase 3 registered final_test guard isolation."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from circuitsentry.data.splits import (
    FinalTestAccessError,
    REGISTERED_FINAL_AUTH_TOKEN,
    load_dev_partition_csv,
    load_excluded_near_duplicate_csv,
    load_registered_final_test_csv,
)


@pytest.mark.unit
def test_dev_runner_remains_blocked_while_registered_loader_requires_token(tmp_path: Path) -> None:
    """Verify development partition loader still blocks final_test and registered loader requires auth token."""
    with pytest.raises(FinalTestAccessError):
        load_dev_partition_csv(tmp_path, Path("splits"), "final_test", ["pcb1"])

    with pytest.raises(FinalTestAccessError):
        load_registered_final_test_csv(tmp_path, Path("splits"), benchmark_authorization="INVALID", categories=["pcb1"])

    with pytest.raises(FinalTestAccessError):
        load_excluded_near_duplicate_csv(tmp_path, Path("splits"), benchmark_authorization="", categories=["pcb1"])

    splits_dir = tmp_path / "splits"
    splits_dir.mkdir(parents=True)
    pd.DataFrame({
        "category": ["pcb1"],
        "filename": ["000.JPG"],
        "derived_partition": ["final_test"],
    }).to_csv(splits_dir / "final_test.csv", index=False)

    df = load_registered_final_test_csv(
        tmp_path,
        Path("splits"),
        benchmark_authorization=REGISTERED_FINAL_AUTH_TOKEN,
        categories=["pcb1"],
    )
    assert len(df) == 1
    assert df.iloc[0]["filename"] == "000.JPG"
