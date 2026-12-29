"""Integration tests for Phase 2A classical anomaly pipelines, guards, and reproducibility."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from circuitsentry.anomaly_detection.classical import (
    ClassicalAnomalyPipeline,
    ClassicalModelConfig,
    calibrate_normal_quantile_thresholds,
)
from circuitsentry.data.splits import (
    FinalTestAccessError,
    assert_partition_allowed,
    load_dev_partition_csv,
    validate_no_final_test_rows,
)
from circuitsentry.evaluation.metrics import compute_operating_point_metrics, compute_ranking_metrics


@pytest.mark.integration
def test_final_test_access_guard_blocks_all_entry_points(tmp_path: Path) -> None:
    """Verify final_test cannot be requested by name, file, or injected DataFrame rows."""
    with pytest.raises(FinalTestAccessError):
        assert_partition_allowed("final_test")

    with pytest.raises(FinalTestAccessError):
        assert_partition_allowed("excluded_near_duplicates")

    bad_df = pd.DataFrame(
        {
            "category": ["pcb1"],
            "image_label": ["normal"],
            "derived_partition": ["final_test"],
        }
    )
    with pytest.raises(FinalTestAccessError):
        validate_no_final_test_rows(bad_df)

    split_dir = tmp_path / "splits"
    split_dir.mkdir(parents=True, exist_ok=True)
    (split_dir / "final_test.csv").write_text(
        "category,image_label,derived_partition\npcb1,normal,final_test\n",
        encoding="utf-8",
    )
    with pytest.raises(FinalTestAccessError):
        load_dev_partition_csv(tmp_path, Path("splits"), "final_test")


@pytest.mark.integration
@pytest.mark.parametrize("algorithm,use_pca", [("isolation_forest", False), ("one_class_svm", True)])
def test_pipeline_scaler_pca_isolation_score_direction_and_determinism(
    algorithm: str,
    use_pca: bool,
) -> None:
    """Verify scaler/PCA fit isolation, higher=more-anomalous direction, and deterministic runs."""
    rng = np.random.default_rng(42)
    x_train = rng.normal(loc=0.0, scale=1.0, size=(80, 24))
    x_val_norm = rng.normal(loc=0.0, scale=1.0, size=(20, 24))
    x_dev_norm = rng.normal(loc=0.0, scale=1.0, size=(15, 24))
    x_dev_anom = rng.normal(loc=5.5, scale=1.2, size=(15, 24))
    x_dev = np.vstack([x_dev_norm, x_dev_anom])
    y_dev = np.array([0] * 15 + [1] * 15)

    cfg = ClassicalModelConfig(algorithm=algorithm, random_state=42, use_pca=use_pca, pca_variance_ratio=0.95)
    pipe_1 = ClassicalAnomalyPipeline(cfg).fit(x_train)
    scaler_mean_before = pipe_1.scaler.mean_.copy()
    pca_comp_before = pipe_1.pca.components_.copy() if pipe_1.pca is not None else None

    val_scores_1 = pipe_1.score_samples(x_val_norm)
    dev_scores_1 = pipe_1.score_samples(x_dev)

    # Verify scaler and PCA parameters did not change when scoring val/dev
    np.testing.assert_array_equal(pipe_1.scaler.mean_, scaler_mean_before)
    if pca_comp_before is not None and pipe_1.pca is not None:
        np.testing.assert_array_equal(pipe_1.pca.components_, pca_comp_before)

    # Verify higher score = more anomalous
    assert float(dev_scores_1[y_dev == 1].mean()) > float(dev_scores_1[y_dev == 0].mean())
    ranking = compute_ranking_metrics(y_dev, dev_scores_1)
    assert ranking["roc_auc"] > 0.90

    # Verify threshold calibration strictly on val_normal
    thresholds = calibrate_normal_quantile_thresholds(val_scores_1, [0.95, 0.99])
    assert thresholds["p99"] >= thresholds["p95"]
    op = compute_operating_point_metrics(y_dev, dev_scores_1, thresholds["p95"])
    assert op["recall"] > 0.80 and op["fpr"] <= 0.20

    # Verify deterministic repeat run
    pipe_2 = ClassicalAnomalyPipeline(cfg).fit(x_train)
    np.testing.assert_allclose(pipe_2.score_samples(x_val_norm), val_scores_1)
    np.testing.assert_allclose(pipe_2.score_samples(x_dev), dev_scores_1)
