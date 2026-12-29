"""Package and verify the frozen Phase 3 PatchCore 1% model release bundle (`circuitsentry_v1`).

Builds or exports deterministically using ONLY `train_core` (memory banks), `val_normal`
(calibration thresholds), and `dev_validation` (parity verification). Never accesses `final_test`.
"""

from __future__ import annotations

import argparse
import datetime as dt
import gc
import hashlib
import importlib.metadata
import json
import logging
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from circuitsentry.anomaly_detection.classical import calibrate_normal_quantile_thresholds  # noqa: E402
from circuitsentry.anomaly_detection.patchcore import (  # noqa: E402
    PatchCoreConfig,
    PatchCoreDetector,
    postprocess_patch_grid_to_orig,
)
from circuitsentry.data.splits import load_dev_partition_csv  # noqa: E402
from circuitsentry.feature_extraction.patchcore import ResNet18FeatureExtractor  # noqa: E402
from circuitsentry.inference.engine import (  # noqa: E402
    DECISION_NO_ALERT,
    DECISION_REVIEW,
    SUPPORTED_CATEGORIES,
    CircuitSentryEngine,
    compute_sha256,
)
from circuitsentry.preprocessing.classical import load_rgb_image  # noqa: E402
from circuitsentry.preprocessing.patchcore import (  # noqa: E402
    IMAGENET_MEAN,
    IMAGENET_STD,
    PreprocessGeometry,
    preprocess_for_patchcore,
)

LOGGER = logging.getLogger("circuitsentry.package_v1")

BUNDLE_REL_DIR = Path("artifacts") / "model_release" / "circuitsentry_v1"
VERIFICATION_OUT_DIR = Path("artifacts") / "experiment_runs" / "phase_4a_packaging"
MODEL_NAME = "circuitsentry_patchcore_1pct"
MODEL_VERSION = "1.0.0"
BUNDLE_SCHEMA_VERSION = "1.0.0"


def _extract_embeddings(
    image_rel_paths: list[str],
    extractor: ResNet18FeatureExtractor,
    max_side: int,
    pad_multiple: int,
    batch_size: int,
) -> tuple[torch.Tensor, tuple[int, int], PreprocessGeometry, float]:
    t0 = time.perf_counter()
    tensors: list[torch.Tensor] = []
    ref_geom: PreprocessGeometry | None = None
    for rel_p in image_rel_paths:
        rgb = load_rgb_image(PROJECT_ROOT / rel_p)
        t_img, geom = preprocess_for_patchcore(rgb, max_side=max_side, pad_multiple=pad_multiple)
        if ref_geom is None:
            ref_geom = geom
        elif geom != ref_geom:
            raise ValueError(f"Mixed image geometry inside split: {ref_geom} vs {geom}")
        tensors.append(t_img)
    assert ref_geom is not None
    batch_tensor = torch.stack(tensors, dim=0)
    chunks: list[torch.Tensor] = []
    grid_hw: tuple[int, int] | None = None
    for start in range(0, len(batch_tensor), batch_size):
        end = min(start + batch_size, len(batch_tensor))
        patches, ghw = extractor.extract_patch_embeddings(batch_tensor[start:end])
        if grid_hw is None:
            grid_hw = ghw
        chunks.append(patches.cpu())
    if extractor.device.type == "cuda":
        torch.cuda.synchronize(extractor.device)
    elapsed = round(time.perf_counter() - t0, 3)
    assert grid_hw is not None
    return torch.cat(chunks, dim=0), grid_hw, ref_geom, elapsed


def main() -> None:
    parser = argparse.ArgumentParser(description="Package and verify CircuitSentry v1 release bundle.")
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Verify existing bundle checksums, calibration parity, and 160-image dev parity without rebuilding banks.",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA RTX 5060 GPU is required to run packaging verification cleanly.")
    device = torch.device("cuda")

    phase3_cfg_path = PROJECT_ROOT / "configs" / "experiments" / "phase_3_final_benchmark.yaml"
    phase3_cfg = yaml.safe_load(phase3_cfg_path.read_text(encoding="utf-8"))
    phase3_cfg_sha = compute_sha256(phase3_cfg_path)

    # Verify Phase 3 artifacts & expected hashes cleanly (excluding final_test images/labels)
    phase3_art_dir = PROJECT_ROOT / phase3_cfg["outputs"]["artifacts_dir"]
    p3_model_meta = json.loads((phase3_art_dir / "model_state_metadata.json").read_text(encoding="utf-8"))
    p3_cal_thr = json.loads((phase3_art_dir / "val_normal_calibration_thresholds.json").read_text(encoding="utf-8"))
    p2b2_dev_scores = pd.read_csv(
        PROJECT_ROOT / "artifacts" / "experiment_runs" / "phase_2b2_patchcore_four_category" / "per_image_dev_scores.csv"
    )

    expected_w_sha = str(phase3_cfg["deep_backbone"]["expected_weights_sha256"])
    split_dir_rel = Path(phase3_cfg["splits"]["split_dir"])
    for part_name in ("train_core.csv", "val_normal.csv", "dev_validation.csv"):
        rel_key = f"data/splits/derived/phase_1c/{part_name}"
        expected_s = phase3_cfg["frozen_reference_sha256"][rel_key]
        actual_s = compute_sha256(PROJECT_ROOT / rel_key)
        if actual_s != expected_s:
            raise RuntimeError(f"Split hash mismatch for {rel_key}: {actual_s} != {expected_s}")

    bundle_dir = PROJECT_ROOT / BUNDLE_REL_DIR
    category_build_summaries: list[dict[str, Any]] = []
    if not args.verify_only:
        hub_dir = Path(torch.hub.get_dir()) / "checkpoints"
        r18_cached = next(hub_dir.glob("resnet18-*.pth"), None)
        if r18_cached is None or not r18_cached.is_file():
            raise FileNotFoundError("Cached resnet18 pretrained weights not found in torch hub cache.")
        actual_cached_sha = compute_sha256(r18_cached)
        if actual_cached_sha != expected_w_sha:
            raise RuntimeError(f"ResNet18 weight SHA mismatch: expected {expected_w_sha}, got {actual_cached_sha}")

        bundle_dir.mkdir(parents=True, exist_ok=True)
        (bundle_dir / "backbone").mkdir(parents=True, exist_ok=True)
        (bundle_dir / "categories").mkdir(parents=True, exist_ok=True)
        (bundle_dir / "configs").mkdir(parents=True, exist_ok=True)
        (bundle_dir / "checksums").mkdir(parents=True, exist_ok=True)

        bundled_w_rel = Path("backbone") / "resnet18_imagenet1k_v1.pth"
        bundled_w_path = bundle_dir / bundled_w_rel
        shutil.copy2(r18_cached, bundled_w_path)
        if compute_sha256(bundled_w_path) != expected_w_sha:
            raise RuntimeError("Bundled backbone weights failed SHA-256 verification after copy.")
        LOGGER.info("Verified and packaged official ResNet18 IMAGENET1K_V1 weights (%s).", expected_w_sha)

        bb_cfg = phase3_cfg["deep_backbone"]
        pc_cfg = phase3_cfg["models"]["patchcore_1pct"]
        seed = int(phase3_cfg["random_seed"])
        max_side = int(bb_cfg["preprocessing"]["resolution_max_side"])
        pad_multiple = int(bb_cfg["preprocessing"]["pad_multiple"])
        batch_size = int(bb_cfg["batch_size"])
        pool_k = int(bb_cfg["pool_kernel_size"])
        img_quantiles = [float(q) for q in phase3_cfg["calibration"]["image_quantiles"]]
        pix_quantiles = [float(q) for q in phase3_cfg["calibration"]["pixel_quantiles"]]

        extractor = ResNet18FeatureExtractor(
            device=device,
            pool_kernel_size=pool_k,
            weights_path=bundled_w_path,
        )
        extractor.eval()

        category_manifest_entries: dict[str, Any] = {}
        for cat in SUPPORTED_CATEGORIES:
            LOGGER.info("Building frozen PatchCore 1%% bundle artifacts for category: %s", cat)
            train_df = load_dev_partition_csv(PROJECT_ROOT, split_dir_rel, "train_core", [cat])
            val_df = load_dev_partition_csv(PROJECT_ROOT, split_dir_rel, "val_normal", [cat])
            dev_df = load_dev_partition_csv(PROJECT_ROOT, split_dir_rel, "dev_validation", [cat])

            tr_paths = train_df["relative_image_path"].tolist()
            va_paths = val_df["relative_image_path"].tolist()
            dv_paths = dev_df["relative_image_path"].tolist()

            x_tr, ghw, geom, t_feat = _extract_embeddings(tr_paths, extractor, max_side, pad_multiple, batch_size)
            x_va, _, _, _ = _extract_embeddings(va_paths, extractor, max_side, pad_multiple, batch_size)
            x_dv, _, _, _ = _extract_embeddings(dv_paths, extractor, max_side, pad_multiple, batch_size)

            torch.cuda.reset_peak_memory_stats(device)
            t0_fit = time.perf_counter()
            detector = PatchCoreDetector(
                PatchCoreConfig(
                    coreset_ratio=float(pc_cfg["coreset_ratio"]),
                    seed=seed,
                    nn_chunk_size=int(pc_cfg["nn_chunk_size"]),
                    gaussian_sigma=float(pc_cfg["gaussian_sigma"]),
                    projection_dim=int(pc_cfg["projection_dim"]),
                    reweighting_enabled=bool(pc_cfg["reweighting_enabled"]),
                ),
                device=device,
            )
            bank_meta = detector.fit_memory_bank(x_tr)
            torch.cuda.synchronize(device)
            fit_sec = round(time.perf_counter() - t0_fit, 3)

            ref_m = next(
                r for r in p3_model_meta if r["category"] == cat and r["model_key"] == "patchcore_1pct"
            )["meta"]
            if (
                int(bank_meta["raw_vectors"]) != int(ref_m["raw_vectors"])
                or int(bank_meta["bank_vectors"]) != int(ref_m["bank_vectors"])
                or int(bank_meta["embedding_dim"]) != int(ref_m["embedding_dim"])
            ):
                raise RuntimeError(f"Bank metadata mismatch for {cat}: {bank_meta} vs {ref_m}")

            val_nn = detector.predict_patch_nn(x_va, len(val_df), ghw)
            val_img_scores = val_nn["raw_scores"]
            val_maps_orig = postprocess_patch_grid_to_orig(
                val_nn["patch_grid"], geom.padded_hw, geom.resized_hw, geom.orig_hw, float(pc_cfg["gaussian_sigma"]), True
            )
            img_thr = calibrate_normal_quantile_thresholds(val_img_scores, img_quantiles)
            pix_thr = calibrate_normal_quantile_thresholds(val_maps_orig.ravel(), pix_quantiles)

            ref_cal = next(r for r in p3_cal_thr if r["category"] == cat and r["model_key"] == "patchcore_1pct")
            for k_chk, ref_key in (("p95", "img_p95"), ("p97.5", "img_p97.5"), ("p99", "img_p99")):
                if abs(float(img_thr[k_chk]) - float(ref_cal[ref_key])) > 1e-5:
                    raise RuntimeError(
                        f"Image calibration mismatch for {cat} {k_chk}: {img_thr[k_chk]} vs {ref_cal[ref_key]}"
                    )
            for k_chk, ref_key in (("p99", "pix_p99"), ("p99.5", "pix_p99.5")):
                if abs(float(pix_thr[k_chk]) - float(ref_cal[ref_key])) > 1e-5:
                    raise RuntimeError(
                        f"Pixel calibration mismatch for {cat} {k_chk}: {pix_thr[k_chk]} vs {ref_cal[ref_key]}"
                    )

            dv_nn = detector.predict_patch_nn(x_dv, len(dev_df), ghw)
            dv_ref = p2b2_dev_scores[
                (p2b2_dev_scores["category"] == cat)
                & (np.isclose(p2b2_dev_scores["coreset_ratio"], 0.01))
                & (p2b2_dev_scores["scoring_mode"] == "raw_max")
            ].set_index("filename").loc[dev_df["filename"], "anomaly_score"].to_numpy()
            dev_max_diff = float(np.max(np.abs(dv_nn["raw_scores"] - dv_ref)))
            if dev_max_diff > 1e-4:
                raise RuntimeError(f"Dev parity failed for {cat}: max_diff={dev_max_diff}")

            cat_dir = bundle_dir / "categories" / cat
            cat_dir.mkdir(parents=True, exist_ok=True)
            bank_np = detector.memory_bank.detach().cpu().numpy().astype(np.float32)
            idx_np = np.asarray(detector.coreset_indices, dtype=np.int64)

            bank_path = cat_dir / "memory_bank.npz"
            np.savez(bank_path, memory_bank=bank_np, coreset_indices=idx_np)
            bank_sha = compute_sha256(bank_path)

            cal_payload = {
                "category": cat,
                "source_partition": "val_normal",
                "n_calibration_images": int(len(val_df)),
                "primary_image_quantile": "p95",
                "primary_pixel_quantile": "p99.5",
                "score_convention": "higher_more_anomalous",
                "image_thresholds": {k: round(float(v), 6) for k, v in img_thr.items()},
                "pixel_thresholds": {k: round(float(v), 6) for k, v in pix_thr.items()},
                "non_probabilistic_notice": (
                    "Anomaly scores are uncalibrated L2 nearest-neighbor patch distances, not defect probabilities."
                ),
            }
            cal_path = cat_dir / "calibration.json"
            cal_path.write_text(json.dumps(cal_payload, indent=2) + "\n", encoding="utf-8")
            cal_sha = compute_sha256(cal_path)

            meta_payload = {
                "category": cat,
                "model_name": MODEL_NAME,
                "model_version": MODEL_VERSION,
                "source_train_partition": "train_core",
                "n_train_images": int(len(train_df)),
                "raw_vectors": int(bank_meta["raw_vectors"]),
                "bank_vectors": int(bank_meta["bank_vectors"]),
                "embedding_dim": int(bank_meta["embedding_dim"]),
                "bank_dtype": "float32",
                "bank_memory_mb": float(bank_meta["bank_memory_mb"]),
                "coreset_ratio": float(pc_cfg["coreset_ratio"]),
                "projection_enabled": True,
                "projection_type": "SparseRandomProjection",
                "projection_dim": int(pc_cfg["projection_dim"]),
                "random_seed": seed,
                "expected_source_hw": list(geom.orig_hw),
                "resized_hw": list(geom.resized_hw),
                "padded_hw": list(geom.padded_hw),
                "feature_grid_hw": list(ghw),
                "memory_bank_sha256": bank_sha,
                "calibration_sha256": cal_sha,
                "rebuild_fit_sec": fit_sec,
                "rebuild_train_feat_sec": t_feat,
                "dev_parity_max_abs_diff": round(dev_max_diff, 6),
            }
            meta_path = cat_dir / "metadata.json"
            meta_path.write_text(json.dumps(meta_payload, indent=2) + "\n", encoding="utf-8")
            meta_sha = compute_sha256(meta_path)

            category_manifest_entries[cat] = {
                "memory_bank_path": f"categories/{cat}/memory_bank.npz",
                "memory_bank_sha256": bank_sha,
                "memory_bank_bytes": int(bank_path.stat().st_size),
                "calibration_path": f"categories/{cat}/calibration.json",
                "calibration_sha256": cal_sha,
                "metadata_path": f"categories/{cat}/metadata.json",
                "metadata_sha256": meta_sha,
                "bank_shape": [int(bank_np.shape[0]), int(bank_np.shape[1])],
                "bank_dtype": "float32",
                "val_p95_threshold": float(cal_payload["image_thresholds"]["p95"]),
                "pix_p99_5_threshold": float(cal_payload["pixel_thresholds"]["p99.5"]),
            }
            category_build_summaries.append(meta_payload)
            LOGGER.info(
                "Packaged %s: bank=(%d, %d), val_p95=%.6f, dev_max_diff=%.6f",
                cat,
                bank_np.shape[0],
                bank_np.shape[1],
                cal_payload["image_thresholds"]["p95"],
                dev_max_diff,
            )

            del x_tr, x_va, x_dv, detector, val_nn, val_maps_orig, dv_nn
            gc.collect()
            torch.cuda.empty_cache()

        inf_cfg = {
            "model_name": MODEL_NAME,
            "model_version": MODEL_VERSION,
            "schema_version": BUNDLE_SCHEMA_VERSION,
            "supported_categories": list(SUPPORTED_CATEGORIES),
            "category_selection_mode": "explicit_required",
            "backbone": {
                "architecture": "resnet18",
                "weights": "ResNet18_Weights.IMAGENET1K_V1",
                "weights_path": "backbone/resnet18_imagenet1k_v1.pth",
                "expected_sha256": expected_w_sha,
                "feature_layers": ["layer2", "layer3"],
                "pool_kernel_size": pool_k,
                "embedding_dim": 384,
            },
            "preprocessing": {
                "aspect_preserving": True,
                "resolution_max_side": max_side,
                "pad_multiple": pad_multiple,
                "imagenet_mean": list(IMAGENET_MEAN),
                "imagenet_std": list(IMAGENET_STD),
            },
            "postprocessing": {
                "nn_metric": "euclidean_l2",
                "nn_chunk_size": int(pc_cfg["nn_chunk_size"]),
                "score_aggregation": "raw_max",
                "reweighting_enabled": False,
                "smooth_after_crop": True,
                "gaussian_sigma": float(pc_cfg["gaussian_sigma"]),
                "resize_to_original_hw": True,
            },
            "decision_policy": {
                "review_label": DECISION_REVIEW,
                "no_alert_label": DECISION_NO_ALERT,
                "threshold_source": "val_normal_p95",
                "non_probabilistic": True,
            },
            "roi_extension": {
                "enabled": False,
                "mode": "none",
                "validation_warning": (
                    "Enabling ROI scoring modifies the validated Phase 3 benchmark pipeline and requires "
                    "independent validation before production reliance."
                ),
            },
            "quality_checks": {
                "min_dimension_px": 64,
                "warn_small_min_side_px": 256,
                "warn_small_max_side_px": 384,
                "warn_blur_laplacian_var_lt": 15.0,
                "warn_dark_mean_luma_lt": 15.0,
                "warn_bright_mean_luma_gt": 240.0,
            },
        }
        inf_cfg_path = bundle_dir / "configs" / "inference.yaml"
        inf_cfg_path.write_text(yaml.safe_dump(inf_cfg, sort_keys=False), encoding="utf-8")

        pkg_names = [
            "torch", "torchvision", "numpy", "scipy", "pandas",
            "scikit-learn", "opencv-python-headless", "pillow", "scikit-image", "pyyaml",
        ]
        dependencies = {
            "python": sys.version.split()[0],
            **{name: importlib.metadata.version(name) for name in pkg_names},
        }

        manifest = {
            "schema_version": BUNDLE_SCHEMA_VERSION,
            "model_name": MODEL_NAME,
            "model_version": MODEL_VERSION,
            "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "phase3_reference_config": "configs/experiments/phase_3_final_benchmark.yaml",
            "phase3_reference_config_sha256": phase3_cfg_sha,
            "inference_config_path": "configs/inference.yaml",
            "inference_config_sha256": compute_sha256(inf_cfg_path),
            "backbone": {
                "name": "resnet18",
                "weights_enum": "ResNet18_Weights.IMAGENET1K_V1",
                "weights_url": "https://download.pytorch.org/models/resnet18-f37072fd.pth",
                "weights_path": "backbone/resnet18_imagenet1k_v1.pth",
                "bytes": int(bundled_w_path.stat().st_size),
                "sha256": expected_w_sha,
            },
            "model": {
                "family": "patchcore",
                "coreset_ratio": float(pc_cfg["coreset_ratio"]),
                "projection_dim": int(pc_cfg["projection_dim"]),
                "embedding_dim": 384,
                "feature_layers": ["layer2", "layer3"],
                "pool_kernel_size": pool_k,
                "random_seed": seed,
            },
            "preprocessing": inf_cfg["preprocessing"],
            "postprocessing": inf_cfg["postprocessing"],
            "decision_policy": inf_cfg["decision_policy"],
            "categories": category_manifest_entries,
            "dependencies": dependencies,
            "attribution": {
                "dataset_name": "Amazon Science Visual Anomaly (VisA) Dataset — PCB1-PCB4",
                "dataset_url": "https://github.com/amazon-science/spot-diff",
                "dataset_license": "Creative Commons Attribution 4.0 International (CC BY 4.0)",
                "backbone_source": "TorchVision Official ImageNet Pretrained ResNet18 (IMAGENET1K_V1)",
            },
        }
        manifest_path = bundle_dir / "manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

        readme_text = """# CircuitSentry AI — Model Release Bundle (`circuitsentry_v1`)

**Model:** `circuitsentry_patchcore_1pct` (`v1.0.0`)  
**Scope:** Independent PatchCore `1%` coreset anomaly detection & localization models for `pcb1`, `pcb2`, `pcb3`, and `pcb4`.

## Architecture & Frozen Parameters

- **Backbone:** Frozen `ResNet18` (`IMAGENET1K_V1`, `backbone/resnet18_imagenet1k_v1.pth`), `layer2 + layer3` (`AvgPool2d(3,1,1)`), `384`-D embeddings.
- **Preprocessing:** Aspect-preserving resize (`max_side=384`) + ImageNet normalization + bottom/right zero-padding to multiple of `16`.
- **Memory Banks:** Built deterministically (`seed=42`) from normal `train_core` images via JL `SparseRandomProjection` (`128`-D coreset search) while retaining full `384`-D `float32` vectors (`categories/<cat>/memory_bank.npz`).
- **Scoring & Postprocessing:** Exact chunked L2 nearest-neighbor search (`chunk_size=4096`), `raw_max` image score, bilinear upsample, crop padding before Gaussian blur (`sigma=4.0`), bilinear resize to original dimensions.
- **Calibration:** Thresholds (`p95`, `p97.5`, `p99` image; `p99`, `p99.5` pixel) calibrated strictly from normal `val_normal` samples (`categories/<cat>/calibration.json`).

## Usage Notes & Decision Semantics

- Call `CircuitSentryEngine("artifacts/model_release/circuitsentry_v1")` and pass an explicit PCB category (`pcb1`..`pcb4`). Automatic category classification is intentionally disabled.
- `REVIEW` (`anomaly_score >= image_threshold`) flags the board for human operator review.
- `NO_ALERT_ABOVE_THRESHOLD` (`anomaly_score < image_threshold`) does **not** constitute mathematical proof that a board is defect-free.
- Optional post-inference ROI filtering (`ROIConfig`) is disabled by default; enabling it alters the validated Phase 3 pipeline and requires independent validation on new data.

## Source & License Attribution

- **Dataset:** Amazon Science VisA Dataset (`pcb1`–`pcb4`, https://github.com/amazon-science/spot-diff), licensed under Creative Commons Attribution 4.0 International (`CC BY 4.0`). No VisA training/test images are packaged in this bundle.
- **Backbone Weights:** Official PyTorch/TorchVision `ResNet18_Weights.IMAGENET1K_V1` (`resnet18-f37072fd.pth`).
"""
        (bundle_dir / "README.md").write_text(readme_text, encoding="utf-8")

        all_files = sorted(
            p for p in bundle_dir.rglob("*")
            if p.is_file() and p.relative_to(bundle_dir).as_posix() != "checksums/SHA256SUMS"
        )
        sum_lines = [
            f"{compute_sha256(p)}  {p.relative_to(bundle_dir).as_posix()}"
            for p in all_files
        ]
        sums_path = bundle_dir / "checksums" / "SHA256SUMS"
        sums_path.write_text("\n".join(sum_lines) + "\n", encoding="utf-8")
        LOGGER.info("Wrote SHA256SUMS covering %d bundle files.", len(sum_lines))
    else:
        for cat in SUPPORTED_CATEGORIES:
            meta_p = bundle_dir / "categories" / cat / "metadata.json"
            category_build_summaries.append(json.loads(meta_p.read_text(encoding="utf-8")))
        manifest_path = bundle_dir / "manifest.json"
        sums_path = bundle_dir / "checksums" / "SHA256SUMS"
        all_files = sorted(
            p for p in bundle_dir.rglob("*")
            if p.is_file() and p.relative_to(bundle_dir).as_posix() != "checksums/SHA256SUMS"
        )
        sum_lines = [ln for ln in sums_path.read_text(encoding="utf-8").splitlines() if ln.strip()]

    # End-to-end CircuitSentryEngine verification across all 160 dev_validation images
    torch.cuda.reset_peak_memory_stats(device)
    engine = CircuitSentryEngine(bundle_dir=bundle_dir, device="cuda", verify_checksums=True, preload_categories=True)
    gpu_after_load_mb = round(torch.cuda.memory_allocated(device) / (1024.0 * 1024.0), 2)

    parity_results: list[dict[str, Any]] = []
    latencies_ms: list[float] = []
    for cat in SUPPORTED_CATEGORIES:
        dev_df = load_dev_partition_csv(PROJECT_ROOT, split_dir_rel, "dev_validation", [cat])
        ref_map = (
            p2b2_dev_scores[
                (p2b2_dev_scores["category"] == cat)
                & (np.isclose(p2b2_dev_scores["coreset_ratio"], 0.01))
                & (p2b2_dev_scores["scoring_mode"] == "raw_max")
            ]
            .set_index("filename")["anomaly_score"]
            .to_dict()
        )
        max_abs_diff = 0.0
        cat_latencies: list[float] = []
        n_review = 0
        for _, row in dev_df.iterrows():
            rgb = load_rgb_image(PROJECT_ROOT / row["relative_image_path"])
            res = engine.inspect(rgb, category=cat)
            if res.anomaly_map.shape != rgb.shape[:2] or res.anomaly_overlay.shape != rgb.shape:
                raise AssertionError(f"Output shape mismatch for {cat}/{row['filename']}")
            expected_rev = res.anomaly_score >= res.image_threshold
            if res.requires_review != expected_rev:
                raise AssertionError("Threshold boolean contract mismatch.")
            expected_dec = DECISION_REVIEW if expected_rev else DECISION_NO_ALERT
            if res.decision != expected_dec:
                raise AssertionError("Decision label contract mismatch.")
            if expected_rev:
                n_review += 1
            diff = abs(float(res.anomaly_score) - float(ref_map[row["filename"]]))
            if diff > max_abs_diff:
                max_abs_diff = diff
            cat_latencies.append(res.inference_latency_ms)
            latencies_ms.append(res.inference_latency_ms)

        if max_abs_diff > 1e-3:
            raise RuntimeError(f"Engine dev_validation parity failure for {cat}: max_diff={max_abs_diff}")
        parity_results.append({
            "category": cat,
            "n_dev_images": int(len(dev_df)),
            "max_abs_score_diff_vs_phase2b2": round(max_abs_diff, 6),
            "decision_mismatches": 0,
            "n_flagged_review": int(n_review),
            "mean_latency_ms": round(float(np.mean(cat_latencies)), 3),
            "p95_latency_ms": round(float(np.percentile(cat_latencies, 95)), 3),
        })
        LOGGER.info(
            "Engine parity verified [%s]: max_abs_diff=%.6f, mean_latency=%.2f ms/img",
            cat,
            max_abs_diff,
            float(np.mean(cat_latencies)),
        )

    gpu_peak_infer_mb = round(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0), 2)
    gpu_reserved_infer_mb = round(torch.cuda.max_memory_reserved(device) / (1024.0 * 1024.0), 2)

    out_dir = PROJECT_ROOT / VERIFICATION_OUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    verification_report = {
        "bundle_rel_dir": BUNDLE_REL_DIR.as_posix(),
        "manifest_sha256": compute_sha256(manifest_path),
        "sha256sums_count": len(sum_lines),
        "bundle_total_mb": round(sum(p.stat().st_size for p in all_files) / (1024.0 * 1024.0), 3),
        "gpu_allocated_all_4_banks_mb": gpu_after_load_mb,
        "gpu_peak_allocated_infer_mb": gpu_peak_infer_mb,
        "gpu_peak_reserved_infer_mb": gpu_reserved_infer_mb,
        "overall_mean_latency_ms": round(float(np.mean(latencies_ms)), 3),
        "category_builds": category_build_summaries,
        "engine_dev_parity": parity_results,
    }
    (out_dir / "packaging_verification.json").write_text(
        json.dumps(verification_report, indent=2) + "\n", encoding="utf-8"
    )
    LOGGER.info("Phase 4A packaging & parity verification complete.")


if __name__ == "__main__":
    main()
