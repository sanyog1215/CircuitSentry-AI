"""Run Phase 2C Four-Category PaDiM Evaluation & Multi-Model Comparison.

Fits independent spatial multivariate Gaussian models (Cholesky Mahalanobis)
per category (PCB1-PCB4) strictly from `train_core`, calibrates thresholds
strictly from `val_normal`, evaluates ablations (random dims 100 vs 128,
regularization lambdas 0.001 / 0.01 / 0.1, post-crop Gaussian sigma 0 / 2 / 4)
on `dev_validation`, and builds unified comparisons against Phase 2A classical
and Phase 2B2 PatchCore baselines. `final_test` is strictly blocked.
"""

from __future__ import annotations

import argparse
import gc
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

from circuitsentry.anomaly_detection.classical import calibrate_normal_quantile_thresholds  # noqa: E402
from circuitsentry.anomaly_detection.padim import PaDiMConfig, PaDiMDetector  # noqa: E402
from circuitsentry.anomaly_detection.patchcore import postprocess_patch_grid_to_orig  # noqa: E402
from circuitsentry.data.splits import assert_partition_allowed, load_dev_partition_csv  # noqa: E402
from circuitsentry.evaluation.metrics import (  # noqa: E402
    compute_aupro,
    compute_operating_point_metrics,
    compute_pixel_metrics,
    compute_ranking_metrics,
    stratified_bootstrap_ci,
)
from circuitsentry.feature_extraction.patchcore import build_patchcore_extractor  # noqa: E402
from circuitsentry.preprocessing.classical import load_rgb_image  # noqa: E402
from circuitsentry.preprocessing.patchcore import PreprocessGeometry, preprocess_for_patchcore  # noqa: E402

LOGGER = logging.getLogger("circuitsentry.run_padim_four_categories")


def extract_split_embeddings(
    project_root: Path,
    df: pd.DataFrame,
    extractor: torch.nn.Module,
    max_side: int,
    pad_multiple: int,
    batch_size: int,
    split_label: str,
) -> tuple[torch.Tensor, tuple[int, int], PreprocessGeometry, float]:
    """Extract frozen ResNet18 layer2+layer3 patch embeddings onto CPU."""
    t0 = time.perf_counter()
    tensors: list[torch.Tensor] = []
    ref_geom: PreprocessGeometry | None = None
    for _, row in df.iterrows():
        rgb = load_rgb_image(project_root / row["relative_image_path"])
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


def load_binary_masks(project_root: Path, df: pd.DataFrame, orig_hw: tuple[int, int]) -> np.ndarray:
    """Derive in-memory binary evaluation masks (`raw > 0`) without modifying source masks."""
    h, w = orig_hw
    masks = np.zeros((len(df), h, w), dtype=np.uint8)
    for i, (_, row) in enumerate(df.iterrows()):
        m_rel = str(row["relative_mask_path"])
        if not m_rel:
            continue
        with Image.open(project_root / m_rel) as mim:
            arr = np.asarray(mim)
        if arr.shape != (h, w):
            raise ValueError(f"Mask shape mismatch for {m_rel}: {arr.shape} vs {(h, w)}")
        masks[i] = (arr > 0).astype(np.uint8)
    return masks


def evaluate_padim_maps(
    y_dev: np.ndarray,
    gt_masks: np.ndarray,
    val_grid: torch.Tensor,
    dev_grid: torch.Tensor,
    geom: PreprocessGeometry,
    sigma: float,
    smooth_after_crop: bool,
    img_quantiles: list[float],
    pix_quantiles: list[float],
    aupro_fpr_limit: float,
    aupro_num_thresholds: int,
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    """Postprocess Mahalanobis grid, calibrate thresholds on val_normal, and evaluate dev."""
    t_post0 = time.perf_counter()
    val_orig = postprocess_patch_grid_to_orig(
        val_grid,
        padded_hw=geom.padded_hw,
        resized_hw=geom.resized_hw,
        orig_hw=geom.orig_hw,
        gaussian_sigma=sigma,
        smooth_after_crop=smooth_after_crop,
    )
    dev_orig = postprocess_patch_grid_to_orig(
        dev_grid,
        padded_hw=geom.padded_hw,
        resized_hw=geom.resized_hw,
        orig_hw=geom.orig_hw,
        gaussian_sigma=sigma,
        smooth_after_crop=smooth_after_crop,
    )
    post_sec = round(time.perf_counter() - t_post0, 3)

    val_scores = val_orig.max(axis=(1, 2)).astype(np.float64)
    dev_scores = dev_orig.max(axis=(1, 2)).astype(np.float64)
    grid_max_val = val_grid.flatten(start_dim=1).max(dim=1).values.cpu().numpy().astype(np.float64)
    grid_max_dev = dev_grid.flatten(start_dim=1).max(dim=1).values.cpu().numpy().astype(np.float64)

    img_thr = calibrate_normal_quantile_thresholds(val_scores, img_quantiles)
    img_rank = compute_ranking_metrics(y_dev, dev_scores)
    grid_rank = compute_ranking_metrics(y_dev, grid_max_dev)
    boot = stratified_bootstrap_ci(y_dev, dev_scores, n_boot=n_boot, seed=seed)

    pix_thr = calibrate_normal_quantile_thresholds(val_orig.ravel(), pix_quantiles)
    pix_p99 = compute_pixel_metrics(gt_masks, dev_orig, pix_thr["p99"])
    pred995 = dev_orig >= pix_thr["p99.5"]
    gt_bin = gt_masks > 0
    tp995 = int(np.sum(pred995 & gt_bin))
    fp995 = int(np.sum(pred995 & (~gt_bin)))
    fn995 = int(np.sum((~pred995) & gt_bin))
    dice995 = float((2.0 * tp995) / (2 * tp995 + fp995 + fn995)) if (2 * tp995 + fp995 + fn995) > 0 else 0.0
    iou995 = float(tp995 / (tp995 + fp995 + fn995)) if (tp995 + fp995 + fn995) > 0 else 0.0
    aupro = compute_aupro(gt_masks, dev_orig, fpr_limit=aupro_fpr_limit, num_thresholds=aupro_num_thresholds)

    op_metrics: dict[str, Any] = {}
    for qlbl, thr in img_thr.items():
        op = compute_operating_point_metrics(y_dev, dev_scores, thr)
        op_metrics[f"{qlbl}_threshold"] = round(op["threshold"], 5)
        op_metrics[f"{qlbl}_precision"] = round(op["precision"], 5)
        op_metrics[f"{qlbl}_recall"] = round(op["recall"], 5)
        op_metrics[f"{qlbl}_f1"] = round(op["f1"], 5)
        op_metrics[f"{qlbl}_fpr"] = round(op["fpr"], 5)
        op_metrics[f"{qlbl}_fnr"] = round(op["fnr"], 5)
        op_metrics[f"{qlbl}_tn"] = op["tn"]
        op_metrics[f"{qlbl}_fp"] = op["fp"]
        op_metrics[f"{qlbl}_fn"] = op["fn"]
        op_metrics[f"{qlbl}_tp"] = op["tp"]

    return {
        "post_sec": post_sec,
        "val_scores": val_scores,
        "dev_scores": dev_scores,
        "val_grid_max": grid_max_val,
        "dev_grid_max": grid_max_dev,
        "img_thresholds": img_thr,
        "pix_thresholds": pix_thr,
        "bootstrap": boot,
        "dev_orig": dev_orig,
        "metrics": {
            "gaussian_sigma": float(sigma),
            "smooth_after_crop": bool(smooth_after_crop),
            "image_roc_auc": round(img_rank["roc_auc"], 5),
            "image_auc_ci95_low": round(boot["roc_auc"]["ci95_low"], 5),
            "image_auc_ci95_high": round(boot["roc_auc"]["ci95_high"], 5),
            "image_average_precision": round(img_rank["average_precision"], 5),
            "image_ap_ci95_low": round(boot["average_precision"]["ci95_low"], 5),
            "image_ap_ci95_high": round(boot["average_precision"]["ci95_high"], 5),
            "grid_max_roc_auc": round(grid_rank["roc_auc"], 5),
            "grid_max_average_precision": round(grid_rank["average_precision"], 5),
            "val_score_mean": round(float(val_scores.mean()), 5),
            "val_score_std": round(float(val_scores.std()), 5),
            **op_metrics,
            "pixel_auroc": round(pix_p99["pixel_auroc"], 5),
            "pixel_average_precision": round(pix_p99["pixel_average_precision"], 5),
            "aupro_0.30": round(aupro, 5),
            "pix_p99_threshold": round(pix_thr["p99"], 5),
            "pix_p99_dice": round(pix_p99["dice"], 5),
            "pix_p99_iou": round(pix_p99["iou"], 5),
            "pix_p99.5_threshold": round(pix_thr["p99.5"], 5),
            "pix_p99.5_dice": round(dice995, 5),
            "pix_p99.5_iou": round(iou995, 5),
        },
    }


def save_padim_overlays(project_root: Path, fig_dir: Path, samples: list[dict[str, Any]]) -> str:
    """Save 4-category PaDiM primary (100-D, primary lambda, sigma=4.0) localization overlays."""
    fig, axes = plt.subplots(len(samples), 3, figsize=(13.5, 3.2 * len(samples)))
    for r_idx, item in enumerate(samples):
        rgb = load_rgb_image(project_root / item["relative_image_path"])
        amap = item["amap"]
        gt = item["gt_mask"]
        tw = 420
        th = int(round(rgb.shape[0] * tw / rgb.shape[1]))
        rgb_s = cv2.resize(rgb, (tw, th), interpolation=cv2.INTER_AREA)
        amap_s = cv2.resize(amap, (tw, th), interpolation=cv2.INTER_LINEAR)
        gt_s = cv2.resize(gt, (tw, th), interpolation=cv2.INTER_NEAREST)
        if gt_s.max() > 0:
            contours, _ = cv2.findContours(gt_s, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(rgb_s, contours, -1, (0, 255, 0), 2)

        vmin = float(np.percentile(amap_s, 5.0))
        vmax = float(np.percentile(amap_s, 99.8))
        axes[r_idx, 0].imshow(rgb_s)
        axes[r_idx, 0].set_title(
            f"{item['category'].upper()} {item['filename']} ({item['defect_labels']})\nGT green outline",
            fontsize=8.5,
        )
        axes[r_idx, 1].imshow(amap_s, cmap="inferno", vmin=vmin, vmax=max(vmax, vmin + 1e-5))
        axes[r_idx, 1].set_title(
            f"PaDiM 100-D (lambda={item['reg_lambda']}, sigma=4)\nscore={item['score']:.2f} vs p95={item['p95']:.2f}",
            fontsize=8.5,
        )
        norm_map = np.clip((amap_s - vmin) / max(vmax - vmin, 1e-6), 0.0, 1.0)
        heat_bgr = cv2.applyColorMap((norm_map * 255).astype(np.uint8), cv2.COLORMAP_JET)
        heat_rgb = cv2.cvtColor(heat_bgr, cv2.COLOR_BGR2RGB)
        blended = np.clip(0.55 * rgb_s.astype(np.float32) + 0.45 * heat_rgb.astype(np.float32), 0, 255).astype(np.uint8)
        axes[r_idx, 2].imshow(blended)
        axes[r_idx, 2].set_title("Mahalanobis Overlay", fontsize=8.5)
        for c in range(3):
            axes[r_idx, c].axis("off")

    fig.suptitle("Phase 2C Four-Category PaDiM Localization Examples (PCB1-PCB4, dev_validation)", fontsize=12)
    plt.tight_layout()
    out_p = fig_dir / "four_category_padim_overlays.png"
    fig.savefig(out_p, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return out_p.relative_to(project_root).as_posix()


def build_unified_comparison(
    cfg: dict[str, Any],
    padim_df: pd.DataFrame,
    out_dir: Path,
    fig_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """Build per-category & macro unified comparison across Classical, PatchCore 1%/5%, and PaDiM 100/128."""
    comp_cfg = cfg["comparison_inputs"]
    cls_df = pd.read_csv(PROJECT_ROOT / comp_cfg["classical_summary_csv"])
    pc_df = pd.read_csv(PROJECT_ROOT / comp_cfg["patchcore_summary_csv"])
    primary_lam = float(cfg["padim"]["primary_reg_lambda"])
    primary_sig = float(cfg["padim"]["primary_sigma"])

    rows: list[dict[str, Any]] = []
    for cat in cfg["splits"]["categories"]:
        # 1. Best Classical per category (Phase 2A)
        c_best = cls_df[cls_df["category"] == cat].sort_values("roc_auc", ascending=False).iloc[0]
        rows.append({
            "model_family": "Classical Best (Phase 2A)",
            "model_variant": f"{c_best['feature_config']} {c_best['algorithm']} ({int(c_best['resolution_max_side'])}px)",
            "category": cat,
            "image_roc_auc": round(float(c_best["roc_auc"]), 5),
            "image_average_precision": round(float(c_best["average_precision"]), 5),
            "p95_recall": round(float(c_best["p95_recall"]), 5),
            "p95_fpr": round(float(c_best["p95_fpr"]), 5),
            "p95_f1": round(float(c_best["p95_f1"]), 5),
            "pixel_auroc": np.nan,
            "pixel_average_precision": np.nan,
            "aupro_0.30": np.nan,
            "fit_sec": round(float(c_best["fit_sec"]), 3),
            "dev_per_image_ms": round(float(c_best["feat_extract_sec"]) * 1000.0 / (float(c_best["n_train_core"]) + float(c_best["n_val_normal"]) + 40.0), 2),
            "gpu_peak_allocated_mb": 0.0,
            "model_state_mb": np.nan,
        })

        # 2 & 3. PatchCore 1% and 5% (Phase 2B2 raw_max, 384px)
        for ratio_val, tag in [(0.01, "PatchCore 1% (ResNet18 384px)"), (0.05, "PatchCore 5% (ResNet18 384px)")]:
            pr = pc_df[(pc_df["category"] == cat) & (pc_df["coreset_ratio"] == ratio_val) & (pc_df["scoring_mode"] == "raw_max")].iloc[0]
            rows.append({
                "model_family": tag,
                "model_variant": f"JL-128 coreset {int(round(ratio_val*100))}% raw_max",
                "category": cat,
                "image_roc_auc": round(float(pr["image_roc_auc"]), 5),
                "image_average_precision": round(float(pr["image_average_precision"]), 5),
                "p95_recall": round(float(pr["p95_recall"]), 5),
                "p95_fpr": round(float(pr["p95_fpr"]), 5),
                "p95_f1": round(float(pr["p95_f1"]), 5),
                "pixel_auroc": round(float(pr["pixel_auroc"]), 5),
                "pixel_average_precision": round(float(pr["pixel_average_precision"]), 5),
                "aupro_0.30": round(float(pr["aupro_0.30"]), 5),
                "fit_sec": round(float(pr["coreset_sec"]), 3),
                "dev_per_image_ms": round(float(pr["dev_per_image_ms"]), 2),
                "gpu_peak_allocated_mb": round(float(pr["gpu_peak_allocated_mb"]), 2),
                "model_state_mb": round(float(pr["bank_memory_mb"]), 3),
            })

        # 4 & 5. PaDiM 100-D and 128-D (Phase 2C primary lambda & primary sigma)
        for dim_val in [int(d) for d in cfg["padim"]["random_dims_variants"]]:
            pd_r = padim_df[
                (padim_df["category"] == cat)
                & (padim_df["n_random_dims"] == dim_val)
                & (np.isclose(padim_df["reg_lambda"], primary_lam))
                & (np.isclose(padim_df["gaussian_sigma"], primary_sig))
            ].iloc[0]
            rows.append({
                "model_family": f"PaDiM {dim_val}-D (ResNet18 384px)",
                "model_variant": f"d={dim_val}, lambda={primary_lam}, sigma={int(primary_sig)}",
                "category": cat,
                "image_roc_auc": round(float(pd_r["image_roc_auc"]), 5),
                "image_average_precision": round(float(pd_r["image_average_precision"]), 5),
                "p95_recall": round(float(pd_r["p95_recall"]), 5),
                "p95_fpr": round(float(pd_r["p95_fpr"]), 5),
                "p95_f1": round(float(pd_r["p95_f1"]), 5),
                "pixel_auroc": round(float(pd_r["pixel_auroc"]), 5),
                "pixel_average_precision": round(float(pd_r["pixel_average_precision"]), 5),
                "aupro_0.30": round(float(pd_r["aupro_0.30"]), 5),
                "fit_sec": round(float(pd_r["fit_sec"]), 3),
                "dev_per_image_ms": round(float(pd_r["dev_per_image_ms"]), 2),
                "gpu_peak_allocated_mb": round(float(pd_r["gpu_peak_allocated_mb"]), 2),
                "model_state_mb": round(float(pd_r["state_memory_mb"]), 3),
            })

    uni_df = pd.DataFrame(rows)
    macro_cols = [
        "image_roc_auc", "image_average_precision", "p95_recall", "p95_fpr", "p95_f1",
        "pixel_auroc", "pixel_average_precision", "aupro_0.30",
        "fit_sec", "dev_per_image_ms", "gpu_peak_allocated_mb", "model_state_mb",
    ]
    macro_df = uni_df.groupby("model_family", sort=False, as_index=False)[macro_cols].mean().round(5)
    uni_df.to_csv(out_dir / "unified_model_comparison_per_category.csv", index=False)
    macro_df.to_csv(out_dir / "unified_model_comparison_macro.csv", index=False)

    # Visualization comparing all 5 families across PCB1-PCB4
    cats = list(cfg["splits"]["categories"])
    families = [
        "Classical Best (Phase 2A)",
        "PatchCore 1% (ResNet18 384px)",
        "PatchCore 5% (ResNet18 384px)",
        "PaDiM 100-D (ResNet18 384px)",
        "PaDiM 128-D (ResNet18 384px)",
    ]
    colors = ["#7f7f7f", "#2ca02c", "#1f77b4", "#ff7f0e", "#d62728"]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.0))
    x = np.arange(len(cats))
    bw = 0.155
    for idx_f, (fam, col) in enumerate(zip(families, colors)):
        sub = uni_df[uni_df["model_family"] == fam].set_index("category")
        aucs = [float(sub.loc[c, "image_roc_auc"]) for c in cats]
        axes[0].bar(x + (idx_f - 2) * bw, aucs, width=bw, label=fam, color=col)
        if fam != "Classical Best (Phase 2A)":
            aupros = [float(sub.loc[c, "aupro_0.30"]) for c in cats]
            axes[1].bar(x + (idx_f - 2.5) * bw, aupros, width=bw, label=fam, color=col)

    axes[0].set_xticks(x)
    axes[0].set_xticklabels([c.upper() for c in cats])
    axes[0].set_ylim(0.75, 1.03)
    axes[0].set_ylabel("Image ROC AUC")
    axes[0].set_title("Image-Level Ranking: Classical vs PatchCore vs PaDiM")
    axes[0].legend(fontsize=7.5, loc="lower right")

    axes[1].set_xticks(x)
    axes[1].set_xticklabels([c.upper() for c in cats])
    axes[1].set_ylim(0.70, 1.02)
    axes[1].set_ylabel("AUPRO @ FPR<=0.30")
    axes[1].set_title("Region Localization: PatchCore vs PaDiM")
    axes[1].legend(fontsize=7.5, loc="lower right")

    fig.suptitle("Phase 2C Unified Model Family Comparison (dev_validation, PCB1-PCB4)", fontsize=12)
    plt.tight_layout()
    fig_p = fig_dir / "unified_model_comparison.png"
    fig.savefig(fig_p, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return uni_df, macro_df, fig_p.relative_to(PROJECT_ROOT).as_posix()


def run_phase2c(cfg: dict[str, Any], cfg_path: Path) -> dict[str, Any]:
    """Execute full Phase 2C PaDiM experiments across PCB1-PCB4."""
    t0_all = time.perf_counter()
    tracemalloc.start()

    split_cfg = cfg["splits"]
    for key in ("train_partition", "val_partition", "eval_partition"):
        assert_partition_allowed(str(split_cfg[key]))

    seed = int(cfg["random_seed"])
    split_dir_rel = Path(split_cfg["split_dir"])
    categories = [str(c) for c in split_cfg["categories"]]
    max_side = int(cfg["preprocessing"]["resolution_max_side"])
    pad_multiple = int(cfg["preprocessing"]["pad_multiple"])
    batch_size = int(cfg["backbone"]["batch_size"])

    padim_cfg = cfg["padim"]
    dims_list = [int(d) for d in padim_cfg["random_dims_variants"]]
    primary_dim = int(padim_cfg["primary_random_dims"])
    lambdas = [float(l) for l in padim_cfg["reg_lambdas"]]
    primary_lambda = float(padim_cfg["primary_reg_lambda"])
    jitter_sched = tuple(float(j) for j in padim_cfg["jitter_schedule"])
    use_fp64 = bool(padim_cfg["use_float64_covariance"])
    pos_chunk = int(padim_cfg["pos_chunk_size"])
    smooth_after_crop = bool(padim_cfg["smooth_after_crop"])
    sigmas = [float(s) for s in padim_cfg["localization_sigmas"]]
    primary_sigma = float(padim_cfg["primary_sigma"])

    cal_cfg = cfg["calibration"]
    img_quantiles = [float(q) for q in cal_cfg["image_quantiles"]]
    pix_quantiles = [float(q) for q in cal_cfg["pixel_quantiles"]]
    aupro_fpr = float(cal_cfg["aupro_fpr_limit"])
    aupro_thr_n = int(cal_cfg["aupro_num_thresholds"])
    n_boot = int(cal_cfg["bootstrap_replicates"])

    out_dir = PROJECT_ROOT / cfg["outputs"]["artifacts_dir"]
    fig_dir = PROJECT_ROOT / cfg["outputs"]["figures_dir"]
    maps_dir = out_dir / "anomaly_maps"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    maps_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config_snapshot.yaml").write_text(cfg_path.read_text(encoding="utf-8"), encoding="utf-8")

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("CUDA GPU required for Phase 2C PaDiM run.")

    extractor = build_patchcore_extractor(
        str(cfg["backbone"]["name"]),
        device=device,
        pool_kernel_size=int(cfg["backbone"]["pool_kernel_size"]),
    )

    all_rows: list[dict[str, Any]] = []
    reg_diag_rows: list[dict[str, Any]] = []
    gauss_meta_records: list[dict[str, Any]] = []
    dev_score_rows: list[dict[str, Any]] = []
    boot_all: dict[str, Any] = {}
    overlay_samples: list[dict[str, Any]] = []

    for cat in categories:
        LOGGER.info("=== Processing PaDiM category: %s ===", cat)
        train_df = load_dev_partition_csv(PROJECT_ROOT, split_dir_rel, split_cfg["train_partition"], [cat])
        val_df = load_dev_partition_csv(PROJECT_ROOT, split_dir_rel, split_cfg["val_partition"], [cat])
        dev_df = load_dev_partition_csv(PROJECT_ROOT, split_dir_rel, split_cfg["eval_partition"], [cat])

        y_dev = (dev_df["image_label"] == "anomaly").astype(int).to_numpy()
        orig_hw_sample = load_rgb_image(PROJECT_ROOT / dev_df.iloc[0]["relative_image_path"]).shape[:2]
        gt_masks = load_binary_masks(PROJECT_ROOT, dev_df, orig_hw_sample)

        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        x_tr, ghw, geom, t_tr_feat = extract_split_embeddings(
            PROJECT_ROOT, train_df, extractor, max_side, pad_multiple, batch_size, f"{cat}_train"
        )
        x_va, _, _, t_va_feat = extract_split_embeddings(
            PROJECT_ROOT, val_df, extractor, max_side, pad_multiple, batch_size, f"{cat}_val"
        )
        x_dv, _, _, t_dv_feat = extract_split_embeddings(
            PROJECT_ROOT, dev_df, extractor, max_side, pad_multiple, batch_size, f"{cat}_dev"
        )

        for n_dims in dims_list:
            for reg_lam in lambdas:
                torch.cuda.reset_peak_memory_stats(device)
                pcfg = PaDiMConfig(
                    n_random_dims=n_dims,
                    seed=seed,
                    reg_lambda=reg_lam,
                    jitter_schedule=jitter_sched,
                    gaussian_sigma=primary_sigma,
                    smooth_after_crop=smooth_after_crop,
                    use_float64_covariance=use_fp64,
                    pos_chunk_size=pos_chunk,
                )
                det = PaDiMDetector(pcfg, device=device)

                t0_fit = time.perf_counter()
                fit_meta = det.fit(x_tr, num_images=len(train_df), grid_hw=ghw)
                torch.cuda.synchronize()
                fit_sec = round(time.perf_counter() - t0_fit, 3)

                t0_va = time.perf_counter()
                val_grid_out = det.predict_mahalanobis_grid(x_va, batch_size=len(val_df), grid_hw=ghw)
                torch.cuda.synchronize()
                val_mahal_sec = round(time.perf_counter() - t0_va, 4)

                t0_dv = time.perf_counter()
                dev_grid_out = det.predict_mahalanobis_grid(x_dv, batch_size=len(dev_df), grid_hw=ghw)
                torch.cuda.synchronize()
                dev_mahal_sec = round(time.perf_counter() - t0_dv, 4)

                peak_alloc = round(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0), 2)
                peak_res = round(torch.cuda.max_memory_reserved(device) / (1024.0 * 1024.0), 2)

                # Evaluate localization sigmas [0, 2, 4] at primary_lambda; only primary_sigma for other lambdas
                eval_sigmas = sigmas if np.isclose(reg_lam, primary_lambda) else [primary_sigma]
                for sig in eval_sigmas:
                    ev = evaluate_padim_maps(
                        y_dev=y_dev,
                        gt_masks=gt_masks,
                        val_grid=val_grid_out["patch_grid"],
                        dev_grid=dev_grid_out["patch_grid"],
                        geom=geom,
                        sigma=sig,
                        smooth_after_crop=smooth_after_crop,
                        img_quantiles=img_quantiles,
                        pix_quantiles=pix_quantiles,
                        aupro_fpr_limit=aupro_fpr,
                        aupro_num_thresholds=aupro_thr_n,
                        n_boot=n_boot,
                        seed=seed,
                    )
                    per_img_ms = round(((t_dv_feat + dev_mahal_sec) / len(dev_df)) * 1000.0, 2)
                    rec = {
                        "category": cat,
                        "resolution_max_side": max_side,
                        "orig_hw": f"{geom.orig_hw[0]}x{geom.orig_hw[1]}",
                        "feature_grid_hw": f"{ghw[0]}x{ghw[1]}",
                        "num_positions": fit_meta["num_positions"],
                        "n_random_dims": n_dims,
                        "reg_lambda": reg_lam,
                        "initial_cholesky_failures": fit_meta["initial_cholesky_failures"],
                        "final_cholesky_failures": fit_meta["final_cholesky_failures"],
                        "max_added_jitter": fit_meta["max_added_jitter"],
                        "min_raw_dist2_val": round(float(val_grid_out["min_raw_dist2"]), 6),
                        "min_raw_dist2_dev": round(float(dev_grid_out["min_raw_dist2"]), 6),
                        "state_memory_mb": fit_meta["state_memory_mb"],
                        "gpu_peak_allocated_mb": peak_alloc,
                        "gpu_peak_reserved_mb": peak_res,
                        "train_feat_sec": t_tr_feat,
                        "fit_sec": fit_sec,
                        "dev_mahal_sec": dev_mahal_sec,
                        "dev_per_image_ms": per_img_ms,
                        **ev["metrics"],
                    }
                    all_rows.append(rec)

                    if np.isclose(sig, primary_sigma):
                        reg_diag_rows.append(rec)
                        if np.isclose(reg_lam, primary_lambda):
                            boot_all[f"{cat}_d{n_dims}_lam{reg_lam}"] = ev["bootstrap"]
                            p95_thr = ev["img_thresholds"]["p95"]
                            for i_d, (_, drow) in enumerate(dev_df.iterrows()):
                                sc = float(ev["dev_scores"][i_d])
                                dev_score_rows.append({
                                    "category": cat,
                                    "n_random_dims": n_dims,
                                    "reg_lambda": reg_lam,
                                    "filename": drow["filename"],
                                    "relative_image_path": drow["relative_image_path"],
                                    "image_label": drow["image_label"],
                                    "defect_labels": drow["defect_labels"],
                                    "anomaly_score": round(sc, 6),
                                    "grid_max_score": round(float(ev["dev_grid_max"][i_d]), 6),
                                    "p95_threshold": round(p95_thr, 6),
                                    "pred_at_p95": int(sc >= p95_thr),
                                })

                            # Save compact fp16 anomaly maps (pickle-free str filenames)
                            dev_maps_res = np.stack(
                                [cv2.resize(m, (geom.resized_hw[1], geom.resized_hw[0]), interpolation=cv2.INTER_AREA) for m in ev["dev_orig"]],
                                axis=0,
                            ).astype(np.float16)
                            np.savez_compressed(
                                maps_dir / f"{cat}_384px_d{n_dims}_lam{reg_lam}_sigma{int(primary_sigma)}_dev_maps.npz",
                                maps_resized_fp16=dev_maps_res,
                                filenames=dev_df["filename"].to_numpy(dtype=str),
                                image_scores=ev["dev_scores"],
                            )

                            if n_dims == primary_dim:
                                anom_idx = np.where(y_dev == 1)[0]
                                med_idx = int(anom_idx[np.argsort(ev["dev_scores"][anom_idx])[len(anom_idx) // 2]])
                                row_m = dev_df.iloc[med_idx]
                                overlay_samples.append({
                                    "category": cat,
                                    "filename": row_m["filename"],
                                    "relative_image_path": row_m["relative_image_path"],
                                    "defect_labels": row_m["defect_labels"],
                                    "amap": ev["dev_orig"][med_idx],
                                    "gt_mask": gt_masks[med_idx],
                                    "score": float(ev["dev_scores"][med_idx]),
                                    "p95": float(p95_thr),
                                    "reg_lambda": reg_lam,
                                })

                    LOGGER.info(
                        "[%s d=%d lam=%.3f sig=%.1f] ImgAUC=%.4f (grid=%.4f) | PixAUC=%.4f PixAP=%.4f AUPRO=%.4f | fit=%.2fs",
                        cat, n_dims, reg_lam, sig,
                        ev["metrics"]["image_roc_auc"],
                        ev["metrics"]["grid_max_roc_auc"],
                        ev["metrics"]["pixel_auroc"],
                        ev["metrics"]["pixel_average_precision"],
                        ev["metrics"]["aupro_0.30"],
                        fit_sec,
                    )

                gauss_meta_records.append({
                    "category": cat,
                    "n_random_dims": n_dims,
                    "reg_lambda": reg_lam,
                    "fit_sec": fit_sec,
                    "val_mahal_sec": val_mahal_sec,
                    "dev_mahal_sec": dev_mahal_sec,
                    "gpu_peak_allocated_mb": peak_alloc,
                    "gpu_peak_reserved_mb": peak_res,
                    **{k: v for k, v in fit_meta.items() if k != "selected_indices"},
                    "selected_indices_preview": fit_meta["selected_indices"][:10],
                })
                if np.isclose(reg_lam, Lambdas0 := lambdas[0]):  # save full selected_indices once per (cat, d)
                    pass

                del det, val_grid_out, dev_grid_out
                gc.collect()
                torch.cuda.empty_cache()

        del x_tr, x_va, x_dv
        gc.collect()
        torch.cuda.empty_cache()

    del extractor
    gc.collect()
    torch.cuda.empty_cache()

    all_df = pd.DataFrame(all_rows)
    reg_df = pd.DataFrame(reg_diag_rows)
    primary_df = all_df[np.isclose(all_df["reg_lambda"], primary_lambda) & np.isclose(all_df["gaussian_sigma"], primary_sigma)].copy()
    loc_df = all_df[np.isclose(all_df["reg_lambda"], primary_lambda)].copy()

    macro_cols = [
        "image_roc_auc", "image_average_precision", "grid_max_roc_auc",
        "p95_precision", "p95_recall", "p95_f1", "p95_fpr",
        "p97.5_f1", "p99_f1", "p99.5_f1",
        "pixel_auroc", "pixel_average_precision", "aupro_0.30", "pix_p99.5_dice", "pix_p99.5_iou",
        "fit_sec", "dev_per_image_ms", "state_memory_mb", "gpu_peak_allocated_mb",
    ]
    macro_reg_df = reg_df.groupby(["n_random_dims", "reg_lambda"], as_index=False)[macro_cols].mean().round(5)

    all_df.to_csv(out_dir / "all_padim_runs.csv", index=False)
    primary_df.to_csv(out_dir / "per_category_primary_metrics.csv", index=False)
    reg_df.to_csv(out_dir / "regularization_ablation.csv", index=False)
    loc_df.to_csv(out_dir / "localization_diagnostics.csv", index=False)
    macro_reg_df.to_csv(out_dir / "macro_average_metrics.csv", index=False)
    pd.DataFrame(dev_score_rows).to_csv(out_dir / "per_image_dev_scores.csv", index=False)

    # Save exact feature dimension selections cleanly
    from circuitsentry.anomaly_detection.padim import select_random_feature_indices
    feat_sel = {
        f"dim_{d}_seed_{seed}": select_random_feature_indices(384, d, seed=seed).tolist()
        for d in dims_list
    }
    with open(out_dir / "feature_dimension_selection.json", "w", encoding="utf-8") as f:
        json.dump(feat_sel, f, indent=2)
    with open(out_dir / "gaussian_and_covariance_metadata.json", "w", encoding="utf-8") as f:
        json.dump(gauss_meta_records, f, indent=2)
    with open(out_dir / "bootstrap_confidence_intervals.json", "w", encoding="utf-8") as f:
        json.dump(boot_all, f, indent=2)

    fig_ov = save_padim_overlays(PROJECT_ROOT, fig_dir, overlay_samples)
    _, uni_macro, fig_cmp = build_unified_comparison(cfg, all_df, out_dir, fig_dir)

    _, peak_traced_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    total_sec = round(time.perf_counter() - t0_all, 2)

    summary = {
        "experiment_name": cfg["experiment_name"],
        "seed": seed,
        "device": torch.cuda.get_device_name(device),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "final_test_accessed": False,
        "total_runtime_sec": total_sec,
        "peak_python_tracemalloc_mb": round(peak_traced_bytes / (1024.0 * 1024.0), 2),
        "generated_figures": [fig_ov, fig_cmp],
        "macro_reg_summary": macro_reg_df.to_dict(orient="records"),
        "unified_macro_comparison": uni_macro.to_dict(orient="records"),
    }
    with open(out_dir / "runtime_and_memory.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    LOGGER.info("Phase 2C PaDiM complete in %.2fs", total_sec)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 2C Four-Category PaDiM evaluation.")
    parser.add_argument("--config", type=Path, default=Path("configs/experiments/phase_2c_padim_four_category.yaml"))
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    cfg_path = args.config if args.config.is_absolute() else PROJECT_ROOT / args.config
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    meta = run_phase2c(cfg, cfg_path)
    print(json.dumps({"total_runtime_sec": meta["total_runtime_sec"], "peak_ram_mb": meta["peak_python_tracemalloc_mb"]}, indent=2))


if __name__ == "__main__":
    main()
