"""Run Phase 3 Registered Frozen Benchmark on Reserved `final_test`.

Strictly enforces:
1. Pre-flight verification of frozen config hashes, derived split hashes, and backbone weights.
2. Independent category-wise fitting STRICTLY on `train_core` and calibration STRICTLY on `val_normal`.
3. Exact `dev_validation` prediction/metric reproduction BEFORE accessing `final_test`.
4. Blind prediction generation and saving BEFORE reading `final_test` labels or masks.
5. Clean 641-image final benchmark metric computation + original-res visualization export.
6. Separate post-clean sensitivity diagnostic on excluded `pcb1/0187.JPG`.
"""

from __future__ import annotations

import argparse
import datetime as dt
import gc
import hashlib
import importlib.metadata
import json
import logging
import sys
import time
import tracemalloc
from pathlib import Path
from typing import Any

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from circuitsentry.anomaly_detection.classical import (  # noqa: E402
    ClassicalAnomalyPipeline,
    ClassicalModelConfig,
    calibrate_normal_quantile_thresholds,
)
from circuitsentry.anomaly_detection.padim import PaDiMConfig, PaDiMDetector  # noqa: E402
from circuitsentry.anomaly_detection.patchcore import (  # noqa: E402
    PatchCoreConfig,
    PatchCoreDetector,
    postprocess_patch_grid_to_orig,
)
from circuitsentry.data.splits import (  # noqa: E402
    load_dev_partition_csv,
    load_excluded_near_duplicate_csv,
    load_registered_final_test_csv,
)
from circuitsentry.evaluation.metrics import (  # noqa: E402
    compute_aupro,
    compute_operating_point_metrics,
    compute_pixel_metrics,
    compute_ranking_metrics,
    stratified_bootstrap_ci,
)
from circuitsentry.feature_extraction.classical import (  # noqa: E402
    ClassicalFeatureConfig,
    extract_features_for_image,
)
from circuitsentry.feature_extraction.patchcore import build_patchcore_extractor  # noqa: E402
from circuitsentry.preprocessing.classical import load_rgb_image, resize_aspect_preserving  # noqa: E402
from circuitsentry.preprocessing.patchcore import PreprocessGeometry, preprocess_for_patchcore  # noqa: E402

LOGGER = logging.getLogger("circuitsentry.phase3_final_benchmark")


def verify_freeze_and_collect_metadata(cfg: dict[str, Any], cfg_path: Path, device: torch.device) -> dict[str, Any]:
    """Verify all historical config/split/weight SHA-256 hashes before touching final_test."""
    ref_hashes = cfg["frozen_reference_sha256"]
    verified_hashes: dict[str, str] = {}
    for rel_path, expected_sha in ref_hashes.items():
        fpath = PROJECT_ROOT / rel_path
        if not fpath.is_file():
            raise FileNotFoundError(f"Frozen reference file missing: {rel_path}")
        actual_sha = hashlib.sha256(fpath.read_bytes()).hexdigest()
        if actual_sha != expected_sha:
            raise RuntimeError(
                f"Frozen SHA-256 mismatch for {rel_path}: expected {expected_sha}, got {actual_sha}"
            )
        verified_hashes[rel_path] = actual_sha

    hub_dir = Path(torch.hub.get_dir()) / "checkpoints"
    r18_path = next(hub_dir.glob("resnet18-*.pth"), None)
    if r18_path is None or not r18_path.is_file():
        raise FileNotFoundError("Cached ResNet18 pretrained weights not found prior to benchmark.")
    r18_sha = hashlib.sha256(r18_path.read_bytes()).hexdigest()
    expected_w_sha = str(cfg["deep_backbone"]["expected_weights_sha256"])
    if r18_sha != expected_w_sha:
        raise RuntimeError(f"ResNet18 weights SHA-256 mismatch: expected {expected_w_sha}, got {r18_sha}")

    pkg_names = [
        "torch", "torchvision", "numpy", "scipy", "pandas",
        "scikit-learn", "opencv-python-headless", "pillow", "scikit-image", "pyyaml",
    ]
    pkg_versions = {name: importlib.metadata.version(name) for name in pkg_names}

    return {
        "execution_timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "phase3_config_sha256": hashlib.sha256(cfg_path.read_bytes()).hexdigest(),
        "verified_reference_sha256": verified_hashes,
        "backbone_weights_file": r18_path.name,
        "backbone_weights_bytes": int(r18_path.stat().st_size),
        "backbone_weights_sha256": r18_sha,
        "python_version": sys.version.split()[0],
        "gpu_name": torch.cuda.get_device_name(device),
        "cuda_version": torch.version.cuda,
        "package_versions": pkg_versions,
        "random_seed": int(cfg["random_seed"]),
    }


def extract_deep_embeddings_from_paths(
    project_root: Path,
    image_rel_paths: list[str],
    extractor: torch.nn.Module,
    max_side: int,
    pad_multiple: int,
    batch_size: int,
    split_label: str,
) -> tuple[torch.Tensor, tuple[int, int], PreprocessGeometry, float]:
    """Extract frozen ResNet18 layer2+layer3 patch embeddings from image paths only (no labels)."""
    t0 = time.perf_counter()
    tensors: list[torch.Tensor] = []
    ref_geom: PreprocessGeometry | None = None
    for rel_p in image_rel_paths:
        rgb = load_rgb_image(project_root / rel_p)
        t_img, geom = preprocess_for_patchcore(rgb, max_side=max_side, pad_multiple=pad_multiple)
        if ref_geom is None:
            ref_geom = geom
        elif geom != ref_geom:
            raise ValueError(f"Mixed image geometry inside {split_label}: {ref_geom} vs {geom}")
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
        torch.cuda.synchronize()
    elapsed = round(time.perf_counter() - t0, 3)
    assert grid_hw is not None
    return torch.cat(chunks, dim=0), grid_hw, ref_geom, elapsed


def extract_classical_matrix_from_paths(
    project_root: Path,
    image_rel_paths: list[str],
    max_side: int,
    pad_to_square: bool,
    feat_cfg: ClassicalFeatureConfig,
) -> tuple[np.ndarray, float]:
    """Extract classical Color+Texture+HOG feature vectors from image paths only."""
    t0 = time.perf_counter()
    rows: list[np.ndarray] = []
    for rel_p in image_rel_paths:
        rgb = load_rgb_image(project_root / rel_p)
        proc = resize_aspect_preserving(rgb, max_side=max_side, pad_to_square=pad_to_square)
        rows.append(extract_features_for_image(proc, feat_cfg))
    return np.vstack(rows), round(time.perf_counter() - t0, 3)


def load_verified_binary_masks(
    project_root: Path,
    final_df: pd.DataFrame,
    orig_hw: tuple[int, int],
) -> np.ndarray:
    """Derive in-memory binary masks (`raw > 0`) for final_test AFTER predictions are saved."""
    h, w = orig_hw
    masks = np.zeros((len(final_df), h, w), dtype=np.uint8)
    for i, (_, row) in enumerate(final_df.iterrows()):
        lbl = str(row["image_label"]).strip().lower()
        m_rel = str(row["relative_mask_path"])
        if lbl == "normal":
            if m_rel:
                raise ValueError(f"Normal image unexpectedly has mask path: {row['filename']} -> {m_rel}")
            continue
        if not m_rel:
            raise ValueError(f"Anomaly image missing mask path: {row['filename']}")
        with Image.open(project_root / m_rel) as mim:
            arr = np.asarray(mim)
        if arr.shape != (h, w):
            raise ValueError(f"Mask shape mismatch for {m_rel}: {arr.shape} vs {(h, w)}")
        bin_m = (arr > 0).astype(np.uint8)
        if int(bin_m.sum()) == 0:
            raise ValueError(f"Anomaly mask is unexpectedly empty: {m_rel}")
        masks[i] = bin_m
    return masks


def save_orig_resolution_case_exports(
    project_root: Path,
    vis_dir: Path,
    cat: str,
    tag: str,
    rel_image_path: str,
    filename: str,
    defect_labels: str,
    gt_mask: np.ndarray,
    amap_orig: np.ndarray,
    pix_thr_p995: float,
    img_score: float,
    img_thr_p95: float,
) -> dict[str, Any]:
    """Export original-resolution image, GT mask, anomaly map, binary pred, and overlay."""
    case_dir = vis_dir / cat / tag
    case_dir.mkdir(parents=True, exist_ok=True)
    rgb = load_rgb_image(project_root / rel_image_path)

    # Save exact original-resolution components cleanly
    Image.fromarray(rgb).save(case_dir / "original_image.png")
    Image.fromarray((gt_mask * 255).astype(np.uint8)).save(case_dir / "gt_mask.png")

    vmin = float(np.percentile(amap_orig, 5.0))
    vmax = float(np.percentile(amap_orig, 99.8))
    norm = np.clip((amap_orig - vmin) / max(vmax - vmin, 1e-6), 0.0, 1.0)
    heat_bgr = cv2.applyColorMap((norm * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    heat_rgb = cv2.cvtColor(heat_bgr, cv2.COLOR_BGR2RGB)
    Image.fromarray(heat_rgb).save(case_dir / "anomaly_map_inferno.png")

    pred_bin = ((amap_orig >= pix_thr_p995).astype(np.uint8) * 255)
    Image.fromarray(pred_bin).save(case_dir / "thresholded_pred_p99.5.png")

    overlay_bgr = cv2.applyColorMap((norm * 255).astype(np.uint8), cv2.COLORMAP_JET)
    overlay_rgb = cv2.cvtColor(overlay_bgr, cv2.COLOR_BGR2RGB)
    blended = np.clip(0.55 * rgb.astype(np.float32) + 0.45 * overlay_rgb.astype(np.float32), 0, 255).astype(np.uint8)
    if gt_mask.max() > 0:
        contours, _ = cv2.findContours(gt_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(blended, contours, -1, (0, 255, 0), 2)
    Image.fromarray(blended).save(case_dir / "overlay_gt_contour.png")

    return {
        "category": cat,
        "tag": tag,
        "filename": filename,
        "defect_labels": defect_labels,
        "orig_hw": list(rgb.shape[:2]),
        "score": round(img_score, 5),
        "p95_threshold": round(img_thr_p95, 5),
        "export_dir": case_dir.relative_to(project_root).as_posix(),
    }


def save_summary_figures(
    project_root: Path,
    fig_dir: Path,
    cat_summary_df: pd.DataFrame,
    overlay_panel_items: list[dict[str, Any]],
) -> list[str]:
    """Create compact Phase 3 final benchmark comparison & localization montage charts."""
    fig_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []

    cats = ["pcb1", "pcb2", "pcb3", "pcb4"]
    models = ["patchcore_1pct", "patchcore_5pct", "padim_128d", "classical_ct_hog_if"]
    labels = ["PatchCore 1%", "PatchCore 5%", "PaDiM 128-D (λ=0.001)", "Classical CT+HOG IF"]
    colors = ["#2ca02c", "#1f77b4", "#ff7f0e", "#7f7f7f"]

    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.0))
    x = np.arange(len(cats))
    bw = 0.19
    for idx_m, (mkey, mlbl, col) in enumerate(zip(models, labels, colors)):
        sub = cat_summary_df[cat_summary_df["model_key"] == mkey].set_index("category")
        aucs = [float(sub.loc[c, "image_roc_auc"]) for c in cats]
        axes[0].bar(x + (idx_m - 1.5) * bw, aucs, width=bw, label=mlbl, color=col)
        if mkey != "classical_ct_hog_if":
            aupros = [float(sub.loc[c, "aupro_0.30"]) for c in cats]
            axes[1].bar(x + (idx_m - 1.0) * bw, aupros, width=bw, label=mlbl, color=col)

    axes[0].set_xticks(x)
    axes[0].set_xticklabels([c.upper() for c in cats])
    axes[0].set_ylim(0.75, 1.03)
    axes[0].set_ylabel("Image ROC AUC (final_test)")
    axes[0].set_title("Final Test Image-Level ROC AUC (641 Images)")
    axes[0].legend(fontsize=8, loc="lower right")

    axes[1].set_xticks(x)
    axes[1].set_xticklabels([c.upper() for c in cats])
    axes[1].set_ylim(0.70, 1.02)
    axes[1].set_ylabel("AUPRO @ FPR<=0.30 (final_test)")
    axes[1].set_title("Final Test Region Localization AUPRO (641 Images)")
    axes[1].legend(fontsize=8, loc="lower right")

    fig.suptitle("Phase 3 Frozen Final Benchmark Results on Reserved final_test", fontsize=12)
    plt.tight_layout()
    p1 = fig_dir / "final_test_model_comparison.png"
    fig.savefig(p1, dpi=140, bbox_inches="tight")
    plt.close(fig)
    saved.append(p1.relative_to(project_root).as_posix())

    # 4-row primary PatchCore 1% TP localization montage across PCB1-PCB4
    if overlay_panel_items:
        fig2, axes2 = plt.subplots(len(overlay_panel_items), 4, figsize=(15.5, 3.2 * len(overlay_panel_items)))
        for r_i, item in enumerate(overlay_panel_items):
            rgb = load_rgb_image(project_root / item["relative_image_path"])
            gt = item["gt_mask"]
            amap = item["amap"]
            pred_b = (amap >= item["pix_p995"]).astype(np.uint8)

            tw = 420
            th = int(round(rgb.shape[0] * tw / rgb.shape[1]))
            rgb_s = cv2.resize(rgb, (tw, th), interpolation=cv2.INTER_AREA)
            gt_s = cv2.resize(gt, (tw, th), interpolation=cv2.INTER_NEAREST)
            amap_s = cv2.resize(amap, (tw, th), interpolation=cv2.INTER_LINEAR)
            pred_s = cv2.resize(pred_b, (tw, th), interpolation=cv2.INTER_NEAREST)

            if gt_s.max() > 0:
                cnt, _ = cv2.findContours(gt_s, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(rgb_s, cnt, -1, (0, 255, 0), 2)

            vmin = float(np.percentile(amap_s, 5.0))
            vmax = float(np.percentile(amap_s, 99.8))
            axes2[r_i, 0].imshow(rgb_s)
            axes2[r_i, 0].set_title(f"{item['category'].upper()} {item['filename']} ({item['defect_labels']})\nGT green outline", fontsize=8.5)
            axes2[r_i, 1].imshow(amap_s, cmap="inferno", vmin=vmin, vmax=max(vmax, vmin + 1e-5))
            axes2[r_i, 1].set_title(f"PatchCore 1% Map\nscore={item['score']:.3f} vs p95={item['p95']:.3f}", fontsize=8.5)
            axes2[r_i, 2].imshow(pred_s, cmap="gray")
            axes2[r_i, 2].set_title("Binary Pred @ val_p99.5", fontsize=8.5)

            norm_m = np.clip((amap_s - vmin) / max(vmax - vmin, 1e-6), 0.0, 1.0)
            hbgr = cv2.applyColorMap((norm_m * 255).astype(np.uint8), cv2.COLORMAP_JET)
            hrgb = cv2.cvtColor(hbgr, cv2.COLOR_BGR2RGB)
            blended = np.clip(0.55 * rgb_s.astype(np.float32) + 0.45 * hrgb.astype(np.float32), 0, 255).astype(np.uint8)
            axes2[r_i, 3].imshow(blended)
            axes2[r_i, 3].set_title("Final Test Overlay", fontsize=8.5)
            for c_i in range(4):
                axes2[r_i, c_i].axis("off")

        fig2.suptitle("Phase 3 Final Test Localization Examples (PatchCore 1% Primary)", fontsize=12)
        plt.tight_layout()
        p2 = fig_dir / "final_test_patchcore_1pct_overlays.png"
        fig2.savefig(p2, dpi=140, bbox_inches="tight")
        plt.close(fig2)
        saved.append(p2.relative_to(project_root).as_posix())

    return saved


def build_classical_feature_cfg(c_cfg: dict[str, Any]) -> ClassicalFeatureConfig:
    """Reconstruct exact Phase 2A Config B feature extractor."""
    fc = c_cfg["feature_config"]
    return ClassicalFeatureConfig(
        name=str(fc["name"]),
        include_hog=bool(fc["include_hog"]),
        hsv_bins=tuple(int(x) for x in fc["hsv_bins"]),
        lbp_radius_fine=int(fc["lbp_radius_fine"]),
        lbp_points_fine=int(fc["lbp_points_fine"]),
        lbp_radius_coarse=int(fc["lbp_radius_coarse"]),
        lbp_points_coarse=int(fc["lbp_points_coarse"]),
        lbp_grid=tuple(int(x) for x in fc["lbp_grid"]),
        hog_orientations=int(fc["hog_orientations"]),
        hog_pixels_per_cell=tuple(int(x) for x in fc["hog_pixels_per_cell"]),
        hog_cells_per_block=tuple(int(x) for x in fc["hog_cells_per_block"]),
    )


def run_benchmark(cfg_path: Path) -> dict[str, Any]:
    """Execute full Phase 3 frozen benchmark cleanly in strict leakage-free stages."""
    t_all = time.perf_counter()
    tracemalloc.start()

    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    seed = int(cfg["random_seed"])
    auth_token = str(cfg["benchmark_authorization"])
    split_cfg = cfg["splits"]
    split_dir_rel = Path(split_cfg["split_dir"])
    categories = [str(c) for c in split_cfg["categories"]]

    out_dir = PROJECT_ROOT / cfg["outputs"]["artifacts_dir"]
    fig_dir = PROJECT_ROOT / cfg["outputs"]["figures_dir"]
    maps_dir = out_dir / "anomaly_maps"
    vis_dir = out_dir / "visualizations"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    maps_dir.mkdir(parents=True, exist_ok=True)
    vis_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config_snapshot.yaml").write_text(cfg_path.read_text(encoding="utf-8"), encoding="utf-8")

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("CUDA GPU required for Phase 3 benchmark.")

    # TASK 1: Freeze & Checksum Verification BEFORE touching final_test
    freeze_meta = verify_freeze_and_collect_metadata(cfg, cfg_path, device)
    with open(out_dir / "freeze_verification.json", "w", encoding="utf-8") as f:
        json.dump(freeze_meta, f, indent=2)
    LOGGER.info("Task 1 freeze & SHA-256 verification passed cleanly.")

    # Historical dev references for automated reconstruction parity checks
    p2a_dev_scores = pd.read_csv(PROJECT_ROOT / "artifacts/experiment_runs/phase_2a_classical/per_image_dev_scores.csv")
    p2b_dev_scores = pd.read_csv(PROJECT_ROOT / "artifacts/experiment_runs/phase_2b2_patchcore_four_category/per_image_dev_scores.csv")
    p2c_dev_reg = pd.read_csv(PROJECT_ROOT / "artifacts/experiment_runs/phase_2c_padim_four_category/regularization_ablation.csv")

    bb_cfg = cfg["deep_backbone"]
    prep_cfg = bb_cfg["preprocessing"]
    deep_max_side = int(prep_cfg["resolution_max_side"])
    pad_multiple = int(prep_cfg["pad_multiple"])
    batch_size = int(bb_cfg["batch_size"])

    m_cfg = cfg["models"]
    cls_cfg = m_cfg["classical_ct_hog_if"]
    cls_feat_cfg = build_classical_feature_cfg(cls_cfg)
    cls_model_cfg = ClassicalModelConfig(
        algorithm="isolation_forest",
        random_state=seed,
        use_pca=bool(cls_cfg["feature_config"]["use_pca"]),
        pca_variance_ratio=float(cls_cfg["feature_config"]["pca_variance_ratio"]),
        if_n_estimators=int(cls_cfg["algorithm"]["n_estimators"]),
        if_max_samples=cls_cfg["algorithm"]["max_samples"],
        if_contamination=cls_cfg["algorithm"]["contamination"],
    )

    cal_cfg = cfg["calibration"]
    img_quantiles = [float(q) for q in cal_cfg["image_quantiles"]]
    pix_quantiles = [float(q) for q in cal_cfg["pixel_quantiles"]]
    eval_cfg = cfg["evaluation"]
    aupro_fpr = float(eval_cfg["aupro_fpr_limit"])
    aupro_thr_n = int(eval_cfg["aupro_num_thresholds"])
    n_boot = int(eval_cfg["bootstrap_replicates"])

    extractor = build_patchcore_extractor(
        str(bb_cfg["name"]), device=device, pool_kernel_size=int(bb_cfg["pool_kernel_size"])
    )

    parity_records: list[dict[str, Any]] = []
    calibration_records: list[dict[str, Any]] = []
    model_state_records: list[dict[str, Any]] = []
    blind_pred_rows: list[dict[str, Any]] = []
    clean_metric_rows: list[dict[str, Any]] = []
    clean_score_rows: list[dict[str, Any]] = []
    clean_boot_all: dict[str, Any] = {}
    vis_export_records: list[dict[str, Any]] = []
    overlay_panel_items: list[dict[str, Any]] = []
    pooled_scores_by_model: dict[str, list[np.ndarray]] = {
        k: [] for k in ("patchcore_1pct", "patchcore_5pct", "padim_128d", "classical_ct_hog_if")
    }
    pooled_y_true: list[np.ndarray] = []

    for cat in categories:
        LOGGER.info("=== Stage A (Train & Calibrate): %s ===", cat)
        train_df = load_dev_partition_csv(PROJECT_ROOT, split_dir_rel, split_cfg["train_partition"], [cat])
        val_df = load_dev_partition_csv(PROJECT_ROOT, split_dir_rel, split_cfg["val_partition"], [cat])
        dev_df = load_dev_partition_csv(PROJECT_ROOT, split_dir_rel, split_cfg["dev_partition"], [cat])

        tr_paths = train_df["relative_image_path"].tolist()
        va_paths = val_df["relative_image_path"].tolist()
        dv_paths = dev_df["relative_image_path"].tolist()

        # 1. Extract deep train_core, val_normal, dev_validation embeddings
        torch.cuda.empty_cache()
        x_tr_deep, ghw, geom, t_tr_deep = extract_deep_embeddings_from_paths(
            PROJECT_ROOT, tr_paths, extractor, deep_max_side, pad_multiple, batch_size, f"{cat}_tr_deep"
        )
        x_va_deep, _, _, t_va_deep = extract_deep_embeddings_from_paths(
            PROJECT_ROOT, va_paths, extractor, deep_max_side, pad_multiple, batch_size, f"{cat}_va_deep"
        )
        x_dv_deep, _, _, _ = extract_deep_embeddings_from_paths(
            PROJECT_ROOT, dv_paths, extractor, deep_max_side, pad_multiple, batch_size, f"{cat}_dv_deep"
        )

        # 2. Extract classical train_core, val_normal, dev_validation matrices
        x_tr_cls, t_tr_cls = extract_classical_matrix_from_paths(
            PROJECT_ROOT, tr_paths, int(cls_cfg["resolution_max_side"]), bool(cls_cfg["pad_to_square"]), cls_feat_cfg
        )
        x_va_cls, t_va_cls = extract_classical_matrix_from_paths(
            PROJECT_ROOT, va_paths, int(cls_cfg["resolution_max_side"]), bool(cls_cfg["pad_to_square"]), cls_feat_cfg
        )
        x_dv_cls, _ = extract_classical_matrix_from_paths(
            PROJECT_ROOT, dv_paths, int(cls_cfg["resolution_max_side"]), bool(cls_cfg["pad_to_square"]), cls_feat_cfg
        )

        # 3. Fit frozen models strictly on train_core & calibrate strictly on val_normal
        fitted_models: dict[str, dict[str, Any]] = {}

        # A & B: PatchCore 1% and 5%
        for mkey in ("patchcore_1pct", "patchcore_5pct"):
            mc = m_cfg[mkey]
            torch.cuda.reset_peak_memory_stats(device)
            pc_det = PatchCoreDetector(
                PatchCoreConfig(
                    coreset_ratio=float(mc["coreset_ratio"]),
                    seed=seed,
                    nn_chunk_size=int(mc["nn_chunk_size"]),
                    gaussian_sigma=float(mc["gaussian_sigma"]),
                    projection_dim=int(mc["projection_dim"]) if mc["projection_enabled"] else None,
                    reweighting_enabled=bool(mc["reweighting_enabled"]),
                ),
                device=device,
            )
            t0_fit = time.perf_counter()
            bank_meta = pc_det.fit_memory_bank(x_tr_deep)
            torch.cuda.synchronize()
            fit_sec = round(time.perf_counter() - t0_fit, 3)

            val_nn = pc_det.predict_patch_nn(x_va_deep, len(val_df), ghw)
            val_img_scores = val_nn["raw_scores"]
            val_maps_orig = postprocess_patch_grid_to_orig(
                val_nn["patch_grid"], geom.padded_hw, geom.resized_hw, geom.orig_hw, float(mc["gaussian_sigma"]), True
            )
            img_thr = calibrate_normal_quantile_thresholds(val_img_scores, img_quantiles)
            pix_thr = calibrate_normal_quantile_thresholds(val_maps_orig.ravel(), pix_quantiles)

            # Dev parity check
            dv_nn = pc_det.predict_patch_nn(x_dv_deep, len(dev_df), ghw)
            dv_ref = p2b_dev_scores[
                (p2b_dev_scores["category"] == cat)
                & (np.isclose(p2b_dev_scores["coreset_ratio"], float(mc["coreset_ratio"])))
                & (p2b_dev_scores["scoring_mode"] == "raw_max")
            ].set_index("filename").loc[dev_df["filename"], "anomaly_score"].to_numpy()
            max_diff = float(np.max(np.abs(dv_nn["raw_scores"] - dv_ref)))
            if max_diff > 1e-4:
                raise RuntimeError(f"Dev parity check failed for {cat} {mkey}: max_diff={max_diff}")
            parity_records.append({"category": cat, "model_key": mkey, "max_abs_dev_score_diff": round(max_diff, 6), "passed": True})

            fitted_models[mkey] = {
                "detector": pc_det,
                "img_thr": img_thr,
                "pix_thr": pix_thr,
                "fit_sec": fit_sec,
                "train_feat_sec": t_tr_deep,
                "peak_alloc_mb": round(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0), 2),
                "peak_res_mb": round(torch.cuda.max_memory_reserved(device) / (1024.0 * 1024.0), 2),
                "state_mb": bank_meta["bank_memory_mb"],
                "meta": bank_meta,
            }

        # C: PaDiM 128-D lambda=0.001
        pd_c = m_cfg["padim_128d"]
        torch.cuda.reset_peak_memory_stats(device)
        pd_det = PaDiMDetector(
            PaDiMConfig(
                n_random_dims=int(pd_c["n_random_dims"]),
                seed=seed,
                reg_lambda=float(pd_c["reg_lambda"]),
                jitter_schedule=tuple(float(j) for j in pd_c["jitter_schedule"]),
                gaussian_sigma=float(pd_c["gaussian_sigma"]),
                smooth_after_crop=bool(pd_c["smooth_after_crop"]),
                use_float64_covariance=bool(pd_c["use_float64_covariance"]),
                pos_chunk_size=int(pd_c["pos_chunk_size"]),
            ),
            device=device,
        )
        t0_fit = time.perf_counter()
        pd_meta = pd_det.fit(x_tr_deep, num_images=len(train_df), grid_hw=ghw)
        torch.cuda.synchronize()
        pd_fit_sec = round(time.perf_counter() - t0_fit, 3)

        val_pd_scores, _, _ = pd_det.predict_batch(x_va_deep, len(val_df), ghw, geom.padded_hw, geom.resized_hw, geom.orig_hw)
        # Re-obtain val maps directly once cleanly for pixel calibration
        val_pd_grid = pd_det.predict_mahalanobis_grid(x_va_deep, len(val_df), ghw)
        val_pd_maps = postprocess_patch_grid_to_orig(
            val_pd_grid["patch_grid"], geom.padded_hw, geom.resized_hw, geom.orig_hw, float(pd_c["gaussian_sigma"]), True
        )
        val_pd_scores = val_pd_maps.max(axis=(1, 2)).astype(np.float64)
        img_thr_pd = calibrate_normal_quantile_thresholds(val_pd_scores, img_quantiles)
        pix_thr_pd = calibrate_normal_quantile_thresholds(val_pd_maps.ravel(), pix_quantiles)

        # Verify dev ROC AUC and p95_threshold against historical Phase 2C lam=0.001 record
        dv_pd_grid = pd_det.predict_mahalanobis_grid(x_dv_deep, len(dev_df), ghw)
        dv_pd_maps = postprocess_patch_grid_to_orig(
            dv_pd_grid["patch_grid"], geom.padded_hw, geom.resized_hw, geom.orig_hw, float(pd_c["gaussian_sigma"]), True
        )
        dv_pd_scores = dv_pd_maps.max(axis=(1, 2)).astype(np.float64)
        y_dev_cat = (dev_df["image_label"] == "anomaly").astype(int).to_numpy()
        pd_dev_auc = round(compute_ranking_metrics(y_dev_cat, dv_pd_scores)["roc_auc"], 5)
        pd_ref_row = p2c_dev_reg[(p2c_dev_reg["category"] == cat) & (p2c_dev_reg["n_random_dims"] == 128) & (np.isclose(p2c_dev_reg["reg_lambda"], 0.001))].iloc[0]
        if abs(pd_dev_auc - float(pd_ref_row["image_roc_auc"])) > 1e-4 or abs(img_thr_pd["p95"] - float(pd_ref_row["p95_threshold"])) > 1e-3:
            raise RuntimeError(f"Dev parity check failed for {cat} padim_128d: auc={pd_dev_auc} vs {pd_ref_row['image_roc_auc']}")
        parity_records.append({
            "category": cat,
            "model_key": "padim_128d",
            "dev_auc_diff": round(abs(pd_dev_auc - float(pd_ref_row["image_roc_auc"])), 6),
            "val_p95_diff": round(abs(img_thr_pd["p95"] - float(pd_ref_row["p95_threshold"])), 6),
            "passed": True,
        })

        fitted_models["padim_128d"] = {
            "detector": pd_det,
            "img_thr": img_thr_pd,
            "pix_thr": pix_thr_pd,
            "fit_sec": pd_fit_sec,
            "train_feat_sec": t_tr_deep,
            "peak_alloc_mb": round(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0), 2),
            "peak_res_mb": round(torch.cuda.max_memory_reserved(device) / (1024.0 * 1024.0), 2),
            "state_mb": pd_meta["state_memory_mb"],
            "meta": {k: v for k, v in pd_meta.items() if k != "selected_indices"},
        }

        # D: Classical 384px Config B Isolation Forest
        t0_cfit = time.perf_counter()
        cls_pipe = ClassicalAnomalyPipeline(cls_model_cfg).fit(x_tr_cls)
        cls_fit_sec = round(time.perf_counter() - t0_cfit, 4)
        val_cls_scores = cls_pipe.score_samples(x_va_cls)
        img_thr_cls = calibrate_normal_quantile_thresholds(val_cls_scores, img_quantiles)
        cls_pca_meta = cls_pipe.pca_metadata(x_tr_cls.shape[1])

        dv_cls_scores = cls_pipe.score_samples(x_dv_cls)
        cls_ref = p2a_dev_scores[
            (p2a_dev_scores["category"] == cat)
            & (p2a_dev_scores["resolution_max_side"] == 384)
            & (p2a_dev_scores["feature_config"] == "config_b_color_texture_hog")
            & (p2a_dev_scores["algorithm"] == "isolation_forest")
        ].set_index("filename").loc[dev_df["filename"], "anomaly_score"].to_numpy()
        cls_diff = float(np.max(np.abs(dv_cls_scores - cls_ref)))
        if cls_diff > 1e-4:
            raise RuntimeError(f"Dev parity check failed for {cat} classical: max_diff={cls_diff}")
        parity_records.append({"category": cat, "model_key": "classical_ct_hog_if", "max_abs_dev_score_diff": round(cls_diff, 6), "passed": True})

        fitted_models["classical_ct_hog_if"] = {
            "detector": cls_pipe,
            "img_thr": img_thr_cls,
            "pix_thr": None,
            "fit_sec": cls_fit_sec,
            "train_feat_sec": t_tr_cls,
            "peak_alloc_mb": 0.0,
            "peak_res_mb": 0.0,
            "state_mb": None,
            "meta": cls_pca_meta,
        }

        for mkey, minfo in fitted_models.items():
            calibration_records.append({
                "category": cat,
                "model_key": mkey,
                **{f"img_{k}": round(v, 6) for k, v in minfo["img_thr"].items()},
                **({f"pix_{k}": round(v, 6) for k, v in minfo["pix_thr"].items()} if minfo["pix_thr"] else {"pix_p99": None, "pix_p99.5": None}),
            })
            model_state_records.append({
                "category": cat,
                "model_key": mkey,
                "train_feat_sec": minfo["train_feat_sec"],
                "fit_sec": minfo["fit_sec"],
                "state_mb": minfo["state_mb"],
                "peak_alloc_mb": minfo["peak_alloc_mb"],
                "peak_res_mb": minfo["peak_res_mb"],
                "meta": minfo["meta"],
            })

        # Free train/val/dev feature caches before scoring final_test
        del x_tr_deep, x_va_deep, x_dv_deep, x_tr_cls, x_va_cls, x_dv_cls
        gc.collect()
        torch.cuda.empty_cache()

        # =========================================================================
        # STAGE B: BLIND FINAL_TEST PREDICTION GENERATION (Images ONLY, No Labels!)
        # =========================================================================
        LOGGER.info("=== Stage B (Blind final_test Inference): %s ===", cat)
        final_df_full = load_registered_final_test_csv(PROJECT_ROOT, split_dir_rel, auth_token, [cat])
        fin_paths = final_df_full["relative_image_path"].tolist()
        fin_names = final_df_full["filename"].tolist()

        x_fin_deep, _, fin_geom, t_fin_deep = extract_deep_embeddings_from_paths(
            PROJECT_ROOT, fin_paths, extractor, deep_max_side, pad_multiple, batch_size, f"{cat}_final_deep"
        )
        x_fin_cls, t_fin_cls = extract_classical_matrix_from_paths(
            PROJECT_ROOT, fin_paths, int(cls_cfg["resolution_max_side"]), bool(cls_cfg["pad_to_square"]), cls_feat_cfg
        )

        cat_blind_outputs: dict[str, dict[str, Any]] = {}

        for mkey in ("patchcore_1pct", "patchcore_5pct"):
            minfo = fitted_models[mkey]
            det: PatchCoreDetector = minfo["detector"]
            t0_inf = time.perf_counter()
            nn_out = det.predict_patch_nn(x_fin_deep, len(fin_paths), ghw)
            torch.cuda.synchronize()
            inf_nn_sec = round(time.perf_counter() - t0_inf, 4)

            maps_orig = postprocess_patch_grid_to_orig(
                nn_out["patch_grid"], fin_geom.padded_hw, fin_geom.resized_hw, fin_geom.orig_hw, float(m_cfg[mkey]["gaussian_sigma"]), True
            )
            scores = nn_out["raw_scores"]
            cat_blind_outputs[mkey] = {
                "scores": scores,
                "patch_grid": nn_out["patch_grid"].cpu(),
                "sigma": float(m_cfg[mkey]["gaussian_sigma"]),
                "score_sec": inf_nn_sec,
                "feat_sec": t_fin_deep,
            }

            # Persist compact fp16 resized maps before evaluating labels
            maps_res = np.stack(
                [cv2.resize(m, (fin_geom.resized_hw[1], fin_geom.resized_hw[0]), interpolation=cv2.INTER_AREA) for m in maps_orig],
                axis=0,
            ).astype(np.float16)
            np.savez_compressed(
                maps_dir / f"{cat}_{mkey}_final_test_maps.npz",
                maps_resized_fp16=maps_res,
                filenames=np.asarray(fin_names, dtype=str),
                image_scores=scores,
            )
            del maps_orig, maps_res

        # PaDiM blind inference
        pd_minfo = fitted_models["padim_128d"]
        pd_det_cur: PaDiMDetector = pd_minfo["detector"]
        t0_pd_inf = time.perf_counter()
        pd_grid_out = pd_det_cur.predict_mahalanobis_grid(x_fin_deep, len(fin_paths), ghw)
        torch.cuda.synchronize()
        pd_inf_sec = round(time.perf_counter() - t0_pd_inf, 4)

        pd_maps_orig = postprocess_patch_grid_to_orig(
            pd_grid_out["patch_grid"], fin_geom.padded_hw, fin_geom.resized_hw, fin_geom.orig_hw, float(pd_c["gaussian_sigma"]), True
        )
        pd_scores = pd_maps_orig.max(axis=(1, 2)).astype(np.float64)
        cat_blind_outputs["padim_128d"] = {
            "scores": pd_scores,
            "patch_grid": pd_grid_out["patch_grid"].cpu(),
            "sigma": float(pd_c["gaussian_sigma"]),
            "score_sec": pd_inf_sec,
            "feat_sec": t_fin_deep,
        }

        pd_maps_res = np.stack(
            [cv2.resize(m, (fin_geom.resized_hw[1], fin_geom.resized_hw[0]), interpolation=cv2.INTER_AREA) for m in pd_maps_orig],
            axis=0,
        ).astype(np.float16)
        np.savez_compressed(
            maps_dir / f"{cat}_padim_128d_final_test_maps.npz",
            maps_resized_fp16=pd_maps_res,
            filenames=np.asarray(fin_names, dtype=str),
            image_scores=pd_scores,
        )
        del pd_maps_orig, pd_maps_res

        # Classical blind inference
        cls_minfo = fitted_models["classical_ct_hog_if"]
        cls_det_cur: ClassicalAnomalyPipeline = cls_minfo["detector"]
        t0_cl_inf = time.perf_counter()
        cl_scores = cls_det_cur.score_samples(x_fin_cls)
        cl_inf_sec = round(time.perf_counter() - t0_cl_inf, 4)
        cat_blind_outputs["classical_ct_hog_if"] = {"scores": cl_scores, "patch_grid": None, "sigma": 0.0, "score_sec": cl_inf_sec, "feat_sec": t_fin_cls}

        # Record blind predictions BEFORE loading labels/masks
        for mkey, bout in cat_blind_outputs.items():
            thr_map = fitted_models[mkey]["img_thr"]
            for idx_f, fname in enumerate(fin_names):
                sc = float(bout["scores"][idx_f])
                blind_pred_rows.append({
                    "category": cat,
                    "model_key": mkey,
                    "filename": fname,
                    "anomaly_score": round(sc, 6),
                    "p95_threshold": round(thr_map["p95"], 6),
                    "pred_at_p95": int(sc >= thr_map["p95"]),
                    "pred_at_p97.5": int(sc >= thr_map["p97.5"]),
                    "pred_at_p99": int(sc >= thr_map["p99"]),
                })

        del x_fin_deep, x_fin_cls
        gc.collect()
        torch.cuda.empty_cache()

        # =========================================================================
        # STAGE C: FINAL_TEST CLEAN EVALUATION (Labels & Masks Loaded Post-Prediction)
        # =========================================================================
        LOGGER.info("=== Stage C (Evaluate Clean final_test Metrics): %s ===", cat)
        y_fin = (final_df_full["image_label"] == "anomaly").astype(int).to_numpy()
        pooled_y_true.append(y_fin)
        gt_masks = load_verified_binary_masks(PROJECT_ROOT, final_df_full, fin_geom.orig_hw)

        for mkey in ("patchcore_1pct", "patchcore_5pct", "padim_128d", "classical_ct_hog_if"):
            bout = cat_blind_outputs[mkey]
            minfo = fitted_models[mkey]
            scores = bout["scores"]
            pooled_scores_by_model[mkey].append(scores)
            thr_map = minfo["img_thr"]

            img_rank = compute_ranking_metrics(y_fin, scores)
            boot = stratified_bootstrap_ci(y_fin, scores, n_boot=n_boot, seed=seed)
            clean_boot_all[f"{cat}_{mkey}"] = boot

            per_img_ms = round(((bout["feat_sec"] + bout["score_sec"]) / len(fin_paths)) * 1000.0, 2)
            row_m: dict[str, Any] = {
                "category": cat,
                "model_key": mkey,
                "n_final_normal": int((y_fin == 0).sum()),
                "n_final_anomaly": int((y_fin == 1).sum()),
                "orig_hw": f"{fin_geom.orig_hw[0]}x{fin_geom.orig_hw[1]}",
                "train_feat_sec": minfo["train_feat_sec"],
                "fit_sec": minfo["fit_sec"],
                "e2e_prep_sec": round(float(minfo["train_feat_sec"]) + float(minfo["fit_sec"]), 3),
                "final_infer_per_img_ms": per_img_ms,
                "gpu_peak_allocated_mb": minfo["peak_alloc_mb"],
                "gpu_peak_reserved_mb": minfo["peak_res_mb"],
                "state_memory_mb": minfo["state_mb"],
                "image_roc_auc": round(img_rank["roc_auc"], 5),
                "image_auc_ci95_low": round(boot["roc_auc"]["ci95_low"], 5),
                "image_auc_ci95_high": round(boot["roc_auc"]["ci95_high"], 5),
                "image_average_precision": round(img_rank["average_precision"], 5),
                "image_ap_ci95_low": round(boot["average_precision"]["ci95_low"], 5),
                "image_ap_ci95_high": round(boot["average_precision"]["ci95_high"], 5),
            }
            for qlbl, thr in thr_map.items():
                op = compute_operating_point_metrics(y_fin, scores, thr)
                row_m[f"{qlbl}_threshold"] = round(op["threshold"], 5)
                row_m[f"{qlbl}_precision"] = round(op["precision"], 5)
                row_m[f"{qlbl}_recall"] = round(op["recall"], 5)
                row_m[f"{qlbl}_f1"] = round(op["f1"], 5)
                row_m[f"{qlbl}_fpr"] = round(op["fpr"], 5)
                row_m[f"{qlbl}_fnr"] = round(op["fnr"], 5)
                row_m[f"{qlbl}_tn"] = op["tn"]
                row_m[f"{qlbl}_fp"] = op["fp"]
                row_m[f"{qlbl}_fn"] = op["fn"]
                row_m[f"{qlbl}_tp"] = op["tp"]

            # Pixel localization metrics (for deep models only; processed one model at a time to conserve RAM)
            if bout["patch_grid"] is not None:
                maps_o = postprocess_patch_grid_to_orig(
                    bout["patch_grid"], fin_geom.padded_hw, fin_geom.resized_hw, fin_geom.orig_hw, bout["sigma"], True
                )
                pix_thr = minfo["pix_thr"]
                p99_m = compute_pixel_metrics(gt_masks, maps_o, pix_thr["p99"])
                pred995 = maps_o >= pix_thr["p99.5"]
                gt_bin = gt_masks > 0
                tp995 = int(np.sum(pred995 & gt_bin))
                fp995 = int(np.sum(pred995 & (~gt_bin)))
                fn995 = int(np.sum((~pred995) & gt_bin))
                dice995 = float((2.0 * tp995) / (2 * tp995 + fp995 + fn995)) if (2 * tp995 + fp995 + fn995) > 0 else 0.0
                iou995 = float(tp995 / (tp995 + fp995 + fn995)) if (tp995 + fp995 + fn995) > 0 else 0.0
                aupro = compute_aupro(gt_masks, maps_o, fpr_limit=aupro_fpr, num_thresholds=aupro_thr_n)

                row_m.update({
                    "pixel_auroc": round(p99_m["pixel_auroc"], 5),
                    "pixel_average_precision": round(p99_m["pixel_average_precision"], 5),
                    "aupro_0.30": round(aupro, 5),
                    "pix_p99_threshold": round(pix_thr["p99"], 5),
                    "pix_p99_dice": round(p99_m["dice"], 5),
                    "pix_p99_iou": round(p99_m["iou"], 5),
                    "pix_p99.5_threshold": round(pix_thr["p99.5"], 5),
                    "pix_p99.5_dice": round(dice995, 5),
                    "pix_p99.5_iou": round(iou995, 5),
                })

                # Export selected original-resolution cases for primary PatchCore 1% and PaDiM 128-D
                if mkey in ("patchcore_1pct", "padim_128d"):
                    anom_idx = np.where(y_fin == 1)[0]
                    norm_idx = np.where(y_fin == 0)[0]
                    anom_sorted = anom_idx[np.argsort(scores[anom_idx])]
                    norm_sorted = norm_idx[np.argsort(scores[norm_idx])]
                    med_tp = int(anom_sorted[len(anom_sorted) // 2])
                    hard_fn = int(anom_sorted[0])
                    hard_fp = int(norm_sorted[-1])
                    for ctag, cidx in [
                        (f"{mkey}_median_tp", med_tp),
                        (f"{mkey}_hardest_anom", hard_fn),
                        (f"{mkey}_hardest_norm", hard_fp),
                    ]:
                        vis_rec = save_orig_resolution_case_exports(
                            PROJECT_ROOT, vis_dir, cat, ctag,
                            final_df_full.iloc[cidx]["relative_image_path"],
                            final_df_full.iloc[cidx]["filename"],
                            final_df_full.iloc[cidx]["defect_labels"],
                            gt_masks[cidx], maps_o[cidx], pix_thr["p99.5"],
                            float(scores[cidx]), float(thr_map["p95"]),
                        )
                        vis_export_records.append(vis_rec)

                    if mkey == "patchcore_1pct":
                        overlay_panel_items.append({
                            "category": cat,
                            "filename": final_df_full.iloc[med_tp]["filename"],
                            "relative_image_path": final_df_full.iloc[med_tp]["relative_image_path"],
                            "defect_labels": final_df_full.iloc[med_tp]["defect_labels"],
                            "gt_mask": gt_masks[med_tp],
                            "amap": maps_o[med_tp].copy(),
                            "pix_p995": pix_thr["p99.5"],
                            "score": float(scores[med_tp]),
                            "p95": float(thr_map["p95"]),
                        })
                del maps_o
                gc.collect()
            else:
                row_m.update({
                    "pixel_auroc": np.nan,
                    "pixel_average_precision": np.nan,
                    "aupro_0.30": np.nan,
                    "pix_p99_threshold": np.nan,
                    "pix_p99_dice": np.nan,
                    "pix_p99_iou": np.nan,
                    "pix_p99.5_threshold": np.nan,
                    "pix_p99.5_dice": np.nan,
                    "pix_p99.5_iou": np.nan,
                })

            clean_metric_rows.append(row_m)
            for i_f, (_, frow) in enumerate(final_df_full.iterrows()):
                sc = float(scores[i_f])
                clean_score_rows.append({
                    "category": cat,
                    "model_key": mkey,
                    "filename": frow["filename"],
                    "relative_image_path": frow["relative_image_path"],
                    "image_label": frow["image_label"],
                    "defect_labels": frow["defect_labels"],
                    "anomaly_score": round(sc, 6),
                    "p95_threshold": round(thr_map["p95"], 6),
                    "pred_at_p95": int(sc >= thr_map["p95"]),
                    "pred_at_p97.5": int(sc >= thr_map["p97.5"]),
                    "pred_at_p99": int(sc >= thr_map["p99"]),
                })

            LOGGER.info(
                "[final_test %s | %s] ImgAUC=%.4f PixAUC=%s AUPRO=%s p95_F1=%.4f (R=%.2f FPR=%.2f)",
                cat, mkey, row_m["image_roc_auc"],
                f"{row_m['pixel_auroc']:.4f}" if not np.isnan(row_m["pixel_auroc"]) else "N/A",
                f"{row_m['aupro_0.30']:.4f}" if not np.isnan(row_m["aupro_0.30"]) else "N/A",
                row_m["p95_f1"], row_m["p95_recall"], row_m["p95_fpr"],
            )

        del fitted_models, cat_blind_outputs, gt_masks
        gc.collect()
        torch.cuda.empty_cache()

    # Persist ALL clean 641-image outputs BEFORE Stage D sensitivity diagnostic
    blind_df = pd.DataFrame(blind_pred_rows)
    clean_cat_df = pd.DataFrame(clean_metric_rows)
    clean_scores_df = pd.DataFrame(clean_score_rows)

    macro_cols = [
        "train_feat_sec", "fit_sec", "e2e_prep_sec", "final_infer_per_img_ms",
        "gpu_peak_allocated_mb", "gpu_peak_reserved_mb", "state_memory_mb",
        "image_roc_auc", "image_average_precision",
        "p95_precision", "p95_recall", "p95_f1", "p95_fpr", "p95_fnr",
        "p97.5_f1", "p99_f1",
        "pixel_auroc", "pixel_average_precision", "aupro_0.30",
        "pix_p99_dice", "pix_p99_iou", "pix_p99.5_dice", "pix_p99.5_iou",
    ]
    macro_df = clean_cat_df.groupby("model_key", sort=False, as_index=False)[macro_cols].mean().round(5)

    # Pooled supplementary image ranking across 641 clean images
    y_pooled = np.concatenate(pooled_y_true, axis=0)
    pooled_rows: list[dict[str, Any]] = []
    for mkey, slist in pooled_scores_by_model.items():
        s_pool = np.concatenate(slist, axis=0)
        prank = compute_ranking_metrics(y_pooled, s_pool)
        pboot = stratified_bootstrap_ci(y_pooled, s_pool, n_boot=n_boot, seed=seed)
        sub_c = clean_scores_df[clean_scores_df["model_key"] == mkey]
        p_op = compute_operating_point_metrics(
            (sub_c["image_label"] == "anomaly").astype(int).to_numpy(),
            sub_c["pred_at_p95"].to_numpy().astype(np.float64),
            threshold=0.5,
        )
        pooled_rows.append({
            "model_key": mkey,
            "n_total": int(len(y_pooled)),
            "pooled_roc_auc": round(prank["roc_auc"], 5),
            "pooled_auc_ci95_low": round(pboot["roc_auc"]["ci95_low"], 5),
            "pooled_auc_ci95_high": round(pboot["roc_auc"]["ci95_high"], 5),
            "pooled_ap": round(prank["average_precision"], 5),
            "pooled_p95_recall": round(p_op["recall"], 5),
            "pooled_p95_fpr": round(p_op["fpr"], 5),
            "pooled_p95_f1": round(p_op["f1"], 5),
        })
    pooled_df = pd.DataFrame(pooled_rows)

    blind_df.to_csv(out_dir / "final_test_predictions_blind.csv", index=False)
    clean_cat_df.to_csv(out_dir / "final_test_per_category_metrics.csv", index=False)
    macro_df.to_csv(out_dir / "final_test_macro_metrics.csv", index=False)
    pooled_df.to_csv(out_dir / "final_test_pooled_metrics.csv", index=False)
    clean_scores_df.to_csv(out_dir / "final_test_per_image_scores.csv", index=False)
    with open(out_dir / "final_test_bootstrap_cis.json", "w", encoding="utf-8") as f:
        json.dump(clean_boot_all, f, indent=2)
    with open(out_dir / "dev_parity_verification.json", "w", encoding="utf-8") as f:
        json.dump(parity_records, f, indent=2)
    with open(out_dir / "val_normal_calibration_thresholds.json", "w", encoding="utf-8") as f:
        json.dump(calibration_records, f, indent=2)
    with open(out_dir / "model_state_metadata.json", "w", encoding="utf-8") as f:
        json.dump(model_state_records, f, indent=2)
    with open(out_dir / "visual_export_manifest.json", "w", encoding="utf-8") as f:
        json.dump(vis_export_records, f, indent=2)

    fig_paths = save_summary_figures(PROJECT_ROOT, fig_dir, clean_cat_df, overlay_panel_items)
    LOGGER.info("Clean 641-image final benchmark metrics and artifacts persisted.")

    # =========================================================================
    # STAGE D: TASK 9 — POST-CLEAN NEAR-DUPLICATE pcb1/0187.JPG DIAGNOSTIC
    # =========================================================================
    LOGGER.info("=== Stage D (Post-Clean Sensitivity Diagnostic: pcb1/0187.JPG) ===")
    excl_df = load_excluded_near_duplicate_csv(PROJECT_ROOT, split_dir_rel, auth_token, ["pcb1"])
    pcb1_tr_df = load_dev_partition_csv(PROJECT_ROOT, split_dir_rel, split_cfg["train_partition"], ["pcb1"])
    pcb1_va_df = load_dev_partition_csv(PROJECT_ROOT, split_dir_rel, split_cfg["val_partition"], ["pcb1"])

    x1_tr_d, ghw1, geom1, _ = extract_deep_embeddings_from_paths(
        PROJECT_ROOT, pcb1_tr_df["relative_image_path"].tolist(), extractor, deep_max_side, pad_multiple, batch_size, "sens_tr"
    )
    x1_va_d, _, _, _ = extract_deep_embeddings_from_paths(
        PROJECT_ROOT, pcb1_va_df["relative_image_path"].tolist(), extractor, deep_max_side, pad_multiple, batch_size, "sens_va"
    )
    x1_ex_d, _, _, _ = extract_deep_embeddings_from_paths(
        PROJECT_ROOT, excl_df["relative_image_path"].tolist(), extractor, deep_max_side, pad_multiple, batch_size, "sens_0187"
    )
    x1_tr_c, _ = extract_classical_matrix_from_paths(
        PROJECT_ROOT, pcb1_tr_df["relative_image_path"].tolist(), int(cls_cfg["resolution_max_side"]), bool(cls_cfg["pad_to_square"]), cls_feat_cfg
    )
    x1_va_c, _ = extract_classical_matrix_from_paths(
        PROJECT_ROOT, pcb1_va_df["relative_image_path"].tolist(), int(cls_cfg["resolution_max_side"]), bool(cls_cfg["pad_to_square"]), cls_feat_cfg
    )
    x1_ex_c, _ = extract_classical_matrix_from_paths(
        PROJECT_ROOT, excl_df["relative_image_path"].tolist(), int(cls_cfg["resolution_max_side"]), bool(cls_cfg["pad_to_square"]), cls_feat_cfg
    )

    sens_results: list[dict[str, Any]] = []
    pcb1_clean_scores = clean_scores_df[clean_scores_df["category"] == "pcb1"]

    for mkey in ("patchcore_1pct", "patchcore_5pct"):
        mc = m_cfg[mkey]
        det_s = PatchCoreDetector(
            PatchCoreConfig(
                coreset_ratio=float(mc["coreset_ratio"]), seed=seed, nn_chunk_size=int(mc["nn_chunk_size"]),
                gaussian_sigma=float(mc["gaussian_sigma"]), projection_dim=int(mc["projection_dim"]), reweighting_enabled=False,
            ),
            device=device,
        )
        det_s.fit_memory_bank(x1_tr_d)
        va_s = det_s.predict_patch_nn(x1_va_d, len(pcb1_va_df), ghw1)["raw_scores"]
        ex_s = float(det_s.predict_patch_nn(x1_ex_d, len(excl_df), ghw1)["raw_scores"][0])
        thr = calibrate_normal_quantile_thresholds(va_s, img_quantiles)
        sub_p1 = pcb1_clean_scores[pcb1_clean_scores["model_key"] == mkey]
        n_sc = sub_p1[sub_p1["image_label"] == "normal"]["anomaly_score"].to_numpy()
        a_sc = sub_p1[sub_p1["image_label"] == "anomaly"]["anomaly_score"].to_numpy()
        sens_results.append({
            "model_key": mkey,
            "excluded_filename": "0187.JPG",
            "score_0187": round(ex_s, 6),
            "val_p95": round(thr["p95"], 6),
            "pred_at_p95": int(ex_s >= thr["p95"]),
            "pcb1_clean_norm_mean": round(float(n_sc.mean()), 5),
            "pcb1_clean_norm_max": round(float(n_sc.max()), 5),
            "pcb1_clean_anom_min": round(float(a_sc.min()), 5),
            "pcb1_clean_anom_mean": round(float(a_sc.mean()), 5),
        })
        del det_s

    pd_s = PaDiMDetector(
        PaDiMConfig(
            n_random_dims=int(pd_c["n_random_dims"]), seed=seed, reg_lambda=float(pd_c["reg_lambda"]),
            jitter_schedule=tuple(float(j) for j in pd_c["jitter_schedule"]), gaussian_sigma=4.0,
            smooth_after_crop=True, use_float64_covariance=True, pos_chunk_size=512,
        ),
        device=device,
    )
    pd_s.fit(x1_tr_d, len(pcb1_tr_df), ghw1)
    va_pd_s, _, _ = pd_s.predict_batch(x1_va_d, len(pcb1_va_df), ghw1, geom1.padded_hw, geom1.resized_hw, geom1.orig_hw)
    ex_pd_s_arr, _, _ = pd_s.predict_batch(x1_ex_d, len(excl_df), ghw1, geom1.padded_hw, geom1.resized_hw, geom1.orig_hw)
    ex_pd_s = float(ex_pd_s_arr[0])
    thr_pd_s = calibrate_normal_quantile_thresholds(va_pd_s, img_quantiles)
    sub_p1_pd = pcb1_clean_scores[pcb1_clean_scores["model_key"] == "padim_128d"]
    n_sc_pd = sub_p1_pd[sub_p1_pd["image_label"] == "normal"]["anomaly_score"].to_numpy()
    a_sc_pd = sub_p1_pd[sub_p1_pd["image_label"] == "anomaly"]["anomaly_score"].to_numpy()
    sens_results.append({
        "model_key": "padim_128d",
        "excluded_filename": "0187.JPG",
        "score_0187": round(ex_pd_s, 6),
        "val_p95": round(thr_pd_s["p95"], 6),
        "pred_at_p95": int(ex_pd_s >= thr_pd_s["p95"]),
        "pcb1_clean_norm_mean": round(float(n_sc_pd.mean()), 5),
        "pcb1_clean_norm_max": round(float(n_sc_pd.max()), 5),
        "pcb1_clean_anom_min": round(float(a_sc_pd.min()), 5),
        "pcb1_clean_anom_mean": round(float(a_sc_pd.mean()), 5),
    })

    cls_s = ClassicalAnomalyPipeline(cls_model_cfg).fit(x1_tr_c)
    va_cl_s = cls_s.score_samples(x1_va_c)
    ex_cl_s = float(cls_s.score_samples(x1_ex_c)[0])
    thr_cl_s = calibrate_normal_quantile_thresholds(va_cl_s, img_quantiles)
    sub_p1_cl = pcb1_clean_scores[pcb1_clean_scores["model_key"] == "classical_ct_hog_if"]
    n_sc_cl = sub_p1_cl[sub_p1_cl["image_label"] == "normal"]["anomaly_score"].to_numpy()
    a_sc_cl = sub_p1_cl[sub_p1_cl["image_label"] == "anomaly"]["anomaly_score"].to_numpy()
    sens_results.append({
        "model_key": "classical_ct_hog_if",
        "excluded_filename": "0187.JPG",
        "score_0187": round(ex_cl_s, 6),
        "val_p95": round(thr_cl_s["p95"], 6),
        "pred_at_p95": int(ex_cl_s >= thr_cl_s["p95"]),
        "pcb1_clean_norm_mean": round(float(n_sc_cl.mean()), 5),
        "pcb1_clean_norm_max": round(float(n_sc_cl.max()), 5),
        "pcb1_clean_anom_min": round(float(a_sc_cl.min()), 5),
        "pcb1_clean_anom_mean": round(float(a_sc_cl.mean()), 5),
    })

    with open(out_dir / "near_duplicate_sensitivity_pcb1_0187.json", "w", encoding="utf-8") as f:
        json.dump(sens_results, f, indent=2)

    del extractor, x1_tr_d, x1_va_d, x1_ex_d, x1_tr_c, x1_va_c, x1_ex_c
    gc.collect()
    torch.cuda.empty_cache()

    _, peak_traced_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    total_sec = round(time.perf_counter() - t_all, 2)

    runtime_summary = {
        "experiment_name": cfg["experiment_name"],
        "execution_timestamp_utc": freeze_meta["execution_timestamp_utc"],
        "total_runtime_sec": total_sec,
        "peak_python_tracemalloc_mb": round(peak_traced_bytes / (1024.0 * 1024.0), 2),
        "generated_figures": fig_paths,
        "macro_summary": macro_df.to_dict(orient="records"),
        "pooled_summary": pooled_rows,
        "sensitivity_0187": sens_results,
    }
    with open(out_dir / "runtime_and_memory.json", "w", encoding="utf-8") as f:
        json.dump(runtime_summary, f, indent=2)

    LOGGER.info("Phase 3 Frozen Final Benchmark complete in %.2fs", total_sec)
    return runtime_summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 3 Frozen Final Benchmark on reserved final_test.")
    parser.add_argument("--config", type=Path, default=Path("configs/experiments/phase_3_final_benchmark.yaml"))
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    cfg_path = args.config if args.config.is_absolute() else PROJECT_ROOT / args.config
    res = run_benchmark(cfg_path)
    print(json.dumps({"total_runtime_sec": res["total_runtime_sec"], "peak_ram_mb": res["peak_python_tracemalloc_mb"]}, indent=2))


if __name__ == "__main__":
    main()
