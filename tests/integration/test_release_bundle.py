"""Integration tests verifying the packaged circuitsentry_v1 bundle against dev_validation parity."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from circuitsentry.data.splits import FinalTestAccessError, load_dev_partition_csv
from circuitsentry.inference import (
    DECISION_NO_ALERT,
    DECISION_REVIEW,
    SUPPORTED_CATEGORIES,
    CircuitSentryEngine,
)
from circuitsentry.preprocessing.classical import load_rgb_image

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BUNDLE_DIR = PROJECT_ROOT / "artifacts" / "model_release" / "circuitsentry_v1"
SPLIT_DIR = Path("data/splits/derived/phase_1c")
DEV_REF_CSV = (
    PROJECT_ROOT
    / "artifacts"
    / "experiment_runs"
    / "phase_2b2_patchcore_four_category"
    / "per_image_dev_scores.csv"
)
PHASE3_CAL_JSON = (
    PROJECT_ROOT
    / "artifacts"
    / "experiment_runs"
    / "phase_3_final_benchmark"
    / "val_normal_calibration_thresholds.json"
)


@pytest.mark.skipif(not BUNDLE_DIR.is_dir(), reason="Packaged circuitsentry_v1 bundle not present.")
def test_release_bundle_checksums_banks_and_dev_parity() -> None:
    # Verify final_test remains blocked in dev split loaders
    with pytest.raises(FinalTestAccessError):
        load_dev_partition_csv(PROJECT_ROOT, SPLIT_DIR, "final_test")

    engine = CircuitSentryEngine(bundle_dir=BUNDLE_DIR, device="auto", verify_checksums=True, preload_categories=False)
    assert engine.loaded_categories == ()

    p3_cal = json.loads(PHASE3_CAL_JSON.read_text(encoding="utf-8"))
    ref_df = pd.read_csv(DEV_REF_CSV)

    expected_counts = {"pcb1": 14008, "pcb2": 13972, "pcb3": 11074, "pcb4": 14746}
    for idx, cat in enumerate(SUPPORTED_CATEGORIES, start=1):
        state = engine.load_category(cat)
        assert len(engine.loaded_categories) == idx
        assert tuple(state.memory_bank.shape) == (expected_counts[cat], 384)
        assert state.metadata["embedding_dim"] == 384

        # Check calibration matches Phase 3 frozen val_normal thresholds
        p3_row = next(r for r in p3_cal if r["category"] == cat and r["model_key"] == "patchcore_1pct")
        assert abs(state.img_p95 - float(p3_row["img_p95"])) <= 1e-5
        assert abs(state.pix_p99_5 - float(p3_row["pix_p99.5"])) <= 1e-5

        dev_df = load_dev_partition_csv(PROJECT_ROOT, SPLIT_DIR, "dev_validation", [cat])
        ref_cat = ref_df[
            (ref_df["category"] == cat)
            & (np.isclose(ref_df["coreset_ratio"], 0.01))
            & (ref_df["scoring_mode"] == "raw_max")
        ].set_index("filename")

        # Verify 2 normal + 2 anomaly dev_validation images per category (16 total) for fast CI parity
        sample_rows = pd.concat([
            dev_df[dev_df["image_label"] == "normal"].head(2),
            dev_df[dev_df["image_label"] == "anomaly"].head(2),
        ])
        for _, row in sample_rows.iterrows():
            rgb = load_rgb_image(PROJECT_ROOT / row["relative_image_path"])
            res = engine.inspect(rgb, category=cat)
            ref_score = float(ref_cat.loc[row["filename"], "anomaly_score"])
            assert abs(res.anomaly_score - ref_score) <= 1e-3
            assert res.anomaly_map.shape == rgb.shape[:2]
            assert res.anomaly_overlay.shape == rgb.shape
            assert res.original_height == rgb.shape[0] and res.original_width == rgb.shape[1]
            expected_rev = res.anomaly_score >= res.image_threshold
            assert res.requires_review is expected_rev
            assert res.decision == (DECISION_REVIEW if expected_rev else DECISION_NO_ALERT)

            # Deterministic repeat
            res_rep = engine.inspect(rgb, category=cat)
            assert abs(res.anomaly_score - res_rep.anomaly_score) <= 1e-6
