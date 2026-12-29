"""Run Phase 2B1 PatchCore single-category proof of concept on PCB2.

Trains/constructs PatchCore memory banks strictly from PCB2 normal train_core
images using frozen ImageNet ResNet18 (layer2 + layer3), calibrates thresholds
strictly on val_normal, and evaluates image-level and pixel-level localization
on dev_validation. Explicitly blocks final_test access.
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
from circuitsentry.anomaly_detection.patchcore import (  # noqa: E402
    PatchCoreConfig,
    PatchCoreDetector,
    estimate_memory_bank_bytes,
)
from circuitsentry.data.splits import (  # noqa: E402
    assert_partition_allowed,
    load_dev_partition_csv,
)
from circuitsentry.evaluation.metrics import (  # noqa: E402
    compute_operating_point_metrics,
    compute_pixel_metrics,
    compute_ranking_metrics,
)
from circuitsentry.feature_extraction.patchcore import ResNet18FeatureExtractor  # noqa: E402
from circuitsentry.preprocessing.classical import load_rgb_image  # noqa: E402
from circuitsentry.preprocessing.patchcore import (  # noqa: E402
    PreprocessGeometry,
    preprocess_for_patchcore,
    unpad_and_resize_anomaly_map,
)

LOGGER = logging.getLogger("circuitsentry.run_patchcore_pilot")


def extract_split_embeddings(
    project_root: Path,
    df: pd.DataFrame,
    extractor: ResNet18FeatureExtractor,
    max_side: int,
    pad_multiple: int,
    batch_size: int,
) -> tuple[torch.Tensor, tuple[int, int], PreprocessGeometry, float]:
    """Extract float32 patch embeddings (stored on CPU to conserve VRAM across runs)."""
    t0 = time.perf_counter()
    tensors: list[torch.Tensor] = []
    geoms: list[PreprocessGeometry] = []
    for _, row in df.iterrows():
        rgb = load_rgb_image(project_root / row["relative_image_path"])
        t_img, geom = preprocess_for_patchcore(rgb, max_side=max_side, pad_multiple=pad_multiple)
        tensors.append(t_img)
        geoms.append(geom)

    batch_tensor = torch.stack(tensors, dim=0)
    all_chunks: list[torch.Tensor] = []
    grid_hw: tuple[int, int] | None = None
    for start in range(0, len(batch_tensor), batch_size):
        end = min(start + batch_size, len(batch_tensor))
        patches, ghw = extractor.extract_patch_embeddings(batch_tensor[start:end])
        if grid_hw is None:
            grid_hw = ghw
        all_chunks.append(patches.cpu())

    if extractor.device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = round(time.perf_counter() - t0, 3)
    assert grid_hw is not None
    return torch.cat(all_chunks, dim=0), grid_hw, geoms[0], elapsed


def load_binary_masks(project_root: Path, df: pd.DataFrame, orig_hw: tuple[int, int]) -> np.ndarray:
    """Derive binary ground-truth masks in memory from multi-class masks without altering files."""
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


def save_overlay_figure(
    project_root: Path,
    figures_dir: Path,
    dev_df: pd.DataFrame,
    dev_scores: np.ndarray,
    dev_maps_orig: np.ndarray,
    gt_masks: np.ndarray,
    threshold_p95: float,
    best_label: str,
) -> list[str]:
    """Generate diagnostic overlay montage and score comparison figure."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []

    y_true = (dev_df["image_label"] == "anomaly").astype(int).to_numpy()
    anom_idx = np.where(y_true == 1)[0]
    norm_idx = np.where(y_true == 0)[0]

    # Pick highest-scoring TP, lowest-scoring anomaly (hardest/FN), median anomaly, and highest-scoring normal
    anom_sorted = anom_idx[np.argsort(dev_scores[anom_idx])]
    norm_sorted = norm_idx[np.argsort(dev_scores[norm_idx])]
    picks = [
        ("Highest-Score Anomaly (TP)", int(anom_sorted[-1])),
        ("Median-Score Anomaly", int(anom_sorted[len(anom_sorted) // 2])),
        ("Lowest-Score Anomaly (Hardest)", int(anom_sorted[0])),
        ("Highest-Score Normal (Hardest Normal)", int(norm_sorted[-1])),
    ]

    vmax = float(np.percentile(dev_maps_orig, 99.8))
    vmin = float(np.percentile(dev_maps_orig, 5.0))

    fig, axes = plt.subplots(len(picks), 3, figsize=(13.5, 3.2 * len(picks)))
    for r_idx, (tag, idx_i) in enumerate(picks):
        row = dev_df.iloc[idx_i]
        rgb = load_rgb_image(project_root / row["relative_source_path" if "relative_source_path" in row else "relative_image_path"])
        amap = dev_maps_orig[idx_i]
        gt = gt_masks[idx_i]

        tw = 420
        th = int(round(rgb.shape[0] * tw / rgb.shape[1]))
        rgb_s = cv2.resize(rgb, (tw, th), interpolation=cv2.INTER_AREA)
        amap_s = cv2.resize(amap, (tw, th), interpolation=cv2.INTER_LINEAR)
        gt_s = cv2.resize(gt, (tw, th), interpolation=cv2.INTER_NEAREST)

        # RGB + GT contour
        rgb_gt = rgb_s.copy()
        if gt_s.max() > 0:
            contours, _ = cv2.findContours(gt_s, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(rgb_gt, contours, -1, (0, 255, 0), 2)

        axes[r_idx, 0].imshow(rgb_gt)
        axes[r_idx, 0].set_title(
            f"{tag}\n{row['filename']} ({row['defect_labels']}) | GT green outline",
            fontsize=8.5,
        )
        axes[r_idx, 1].imshow(amap_s, cmap="inferno", vmin=vmin, vmax=max(vmax, vmin + 1e-5))
        axes[r_idx, 1].set_title(
            f"PatchCore Anomaly Map\nscore={dev_scores[idx_i]:.3f} vs val_p95={threshold_p95:.3f}",
            fontsize=8.5,
        )

        # Blended heatmap overlay
        norm_map = np.clip((amap_s - vmin) / max(vmax - vmin, 1e-6), 0.0, 1.0)
        heat_bgr = cv2.applyColorMap((norm_map * 255).astype(np.uint8), cv2.COLORMAP_JET)
        heat_rgb = cv2.cvtColor(heat_bgr, cv2.COLOR_BGR2RGB)
        blended = np.clip(0.55 * rgb_s.astype(np.float32) + 0.45 * heat_rgb.astype(np.float32), 0, 255).astype(np.uint8)
        axes[r_idx, 2].imshow(blended)
        axes[r_idx, 2].set_title("Anomaly Heatmap Overlay", fontsize=8.5)

        for c in range(3):
            axes[r_idx, c].axis("off")

    fig.suptitle(f"Phase 2B1 PatchCore PCB2 Localization Diagnostics ({best_label})", fontsize=12)
    plt.tight_layout()
    p_ov = figures_dir / "pcb2_patchcore_overlays.png"
    fig.savefig(p_ov, dpi=140, bbox_inches="tight")
    plt.close(fig)
    saved.append(p_ov.relative_to(project_root).as_posix())
    return saved


def save_comparison_figure(
    project_root: Path,
    figures_dir: Path,
    results_df: pd.DataFrame,
    classical_pcb2_summary_csv: Path,
) -> str:
    """Plot PatchCore PCB2 configurations alongside Phase 2A classical PCB2 baselines."""
    labels: list[str] = []
    aucs: list[float] = []
    aps: list[float] = []
    colors: list[str] = []

    if classical_pcb2_summary_csv.is_file():
        cdf = pd.read_csv(classical_pcb2_summary_csv)
        csub = cdf[cdf["category"] == "pcb2"]
        best_c = csub.sort_values("roc_auc", ascending=False).iloc[0]
        worst_c = csub.sort_values("roc_auc", ascending=True).iloc[0]
        labels.extend([
            f"Classical Weakest\n({int(worst_c['resolution_max_side'])}px {worst_c['algorithm'][:2].upper()})",
            f"Classical Best PCB2\n({int(best_c['resolution_max_side'])}px CT+HOG IF)",
        ])
        aucs.extend([float(worst_c["roc_auc"]), float(best_c["roc_auc"])])
        aps.extend([float(worst_c["average_precision"]), float(best_c["average_precision"])])
        colors.extend(["#8c8c8c", "#4c72b0"])

    for _, r in results_df.iterrows():
        labels.append(f"PatchCore {int(r['resolution_max_side'])}px\n(coreset {int(round(r['coreset_ratio']*100))}%)")
        aucs.append(float(r["image_roc_auc"]))
        aps.append(float(r["image_average_precision"]))
        colors.append("#2ca02c")

    x = np.arange(len(labels))
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    axes[0].bar(x, aucs, color=colors)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=8.5)
    axes[0].set_ylim(0.5, 1.04)
    axes[0].set_title("PCB2 dev_validation Image-Level ROC AUC")
    axes[0].set_ylabel("ROC AUC")
    for xi, v in zip(x, aucs):
        axes[0].text(xi, v + 0.01, f"{v:.3f}", ha="center", va="bottom", fontsize=8.5)

    axes[1].bar(x, aps, color=colors)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, fontsize=8.5)
    axes[1].set_ylim(0.5, 1.04)
    axes[1].set_title("PCB2 dev_validation Image-Level Average Precision")
    axes[1].set_ylabel("Average Precision")
    for xi, v in zip(x, aps):
        axes[1].text(xi, v + 0.01, f"{v:.3f}", ha="center", va="bottom", fontsize=8.5)

    fig.suptitle("Phase 2B1 PCB2 Pilot: PatchCore (ResNet18) vs. Phase 2A Classical Baselines", fontsize=12)
    plt.tight_layout()
    p_cmp = figures_dir / "pcb2_patchcore_vs_classical.png"
    fig.savefig(p_cmp, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return p_cmp.relative_to(project_root).as_posix()


def run_pilot(config_path: Path) -> dict[str, Any]:
    """Run the controlled PCB2 PatchCore pilot across resolutions and coreset ratios."""
    t_all = time.perf_counter()
    tracemalloc.start()

    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    seed = int(cfg["random_seed"])
    split_cfg = cfg["splits"]
    for key in ("train_partition", "val_partition", "eval_partition"):
        assert_partition_allowed(str(split_cfg[key]))

    cat = str(split_cfg["category"])
    if cat != "pcb2":
        raise ValueError(f"Phase 2B1 pilot is restricted to 'pcb2', got '{cat}'")

    split_dir_rel = Path(split_cfg["split_dir"])
    train_df = load_dev_partition_csv(PROJECT_ROOT, split_dir_rel, split_cfg["train_partition"], [cat])
    val_df = load_dev_partition_csv(PROJECT_ROOT, split_dir_rel, split_cfg["val_partition"], [cat])
    dev_df = load_dev_partition_csv(PROJECT_ROOT, split_dir_rel, split_cfg["eval_partition"], [cat])

    out_dir = PROJECT_ROOT / cfg["outputs"]["artifacts_dir"]
    fig_dir = PROJECT_ROOT / cfg["outputs"]["figures_dir"]
    maps_dir = out_dir / "anomaly_maps"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    maps_dir.mkdir(parents=True, exist_ok=True)

    # Save exact configuration snapshot
    (out_dir / "config_snapshot.yaml").write_text(config_path.read_text(encoding="utf-8"), encoding="utf-8")

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("CUDA GPU expected for Phase 2B1 PatchCore pilot.")

    extractor = ResNet18FeatureExtractor(
        device=device,
        pool_kernel_size=int(cfg["backbone"]["pool_kernel_size"]),
    )

    prep_cfg = cfg["preprocessing"]
    resolutions = [int(r) for r in prep_cfg["resolutions_max_side"]]
    pad_multiple = int(prep_cfg["pad_multiple"])
    batch_size = int(cfg["backbone"]["batch_size"])
    coreset_ratios = [float(c) for c in cfg["patchcore"]["coreset_ratios"]]
    nn_chunk = int(cfg["patchcore"]["nn_chunk_size"])
    gauss_sigma = float(cfg["patchcore"]["gaussian_sigma"])
    img_quantiles = [float(q) for q in cfg["calibration"]["image_quantiles"]]
    pix_quantiles = [float(q) for q in cfg["calibration"]["pixel_quantiles"]]

    y_dev = (dev_df["image_label"] == "anomaly").astype(int).to_numpy()
    orig_hw_sample = load_rgb_image(PROJECT_ROOT / dev_df.iloc[0]["relative_image_path"]).shape[:2]
    gt_masks = load_binary_masks(PROJECT_ROOT, dev_df, orig_hw_sample)

    results_rows: list[dict[str, Any]] = []
    bank_meta_records: list[dict[str, Any]] = []
    all_score_rows: list[dict[str, Any]] = []

    best_score_bundle: dict[str, Any] | None = None

    for max_side in resolutions:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

        x_train, grid_hw, geom, t_tr_feat = extract_split_embeddings(
            PROJECT_ROOT, train_df, extractor, max_side, pad_multiple, batch_size
        )
        x_val, _, _, t_val_feat = extract_split_embeddings(
            PROJECT_ROOT, val_df, extractor, max_side, pad_multiple, batch_size
        )
        x_dev, _, _, t_dev_feat = extract_split_embeddings(
            PROJECT_ROOT, dev_df, extractor, max_side, pad_multiple, batch_size
        )
        patches_per_img = grid_hw[0] * grid_hw[1]

        for ratio in coreset_ratios:
            mem_est = estimate_memory_bank_bytes(
                num_images=len(train_df),
                patches_per_image=patches_per_img,
                embedding_dim=extractor.embedding_dim,
                coreset_ratio=ratio,
            )
            LOGGER.info("Memory estimate (%dpx, ratio=%.2f): %s", max_side, ratio, mem_est)

            torch.cuda.reset_peak_memory_stats(device)
            pc_cfg = PatchCoreConfig(
                coreset_ratio=ratio,
                seed=seed,
                nn_chunk_size=nn_chunk,
                gaussian_sigma=gauss_sigma,
            )
            detector = PatchCoreDetector(pc_cfg, device=device)

            t_cs0 = time.perf_counter()
            bank_info = detector.fit_memory_bank(x_train)
            torch.cuda.synchronize()
            coreset_sec = round(time.perf_counter() - t_cs0, 3)

            t_nn_val0 = time.perf_counter()
            val_scores, val_maps_pad = detector.predict_batch(x_val, len(val_df), grid_hw, geom.padded_hw)
            torch.cuda.synchronize()
            val_nn_sec = round(time.perf_counter() - t_nn_val0, 3)

            t_nn_dev0 = time.perf_counter()
            dev_scores, dev_maps_pad = detector.predict_batch(x_dev, len(dev_df), grid_hw, geom.padded_hw)
            torch.cuda.synchronize()
            dev_nn_sec = round(time.perf_counter() - t_nn_dev0, 3)

            peak_alloc_mb = round(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0), 2)
            peak_res_mb = round(torch.cuda.max_memory_reserved(device) / (1024.0 * 1024.0), 2)

            # Unpad and resize maps to original 1070x1404 for pixel evaluation
            dev_maps_orig = np.stack([unpad_and_resize_anomaly_map(m, geom) for m in dev_maps_pad], axis=0)
            val_maps_res = np.stack([m[: geom.resized_hw[0], : geom.resized_hw[1]] for m in val_maps_pad], axis=0)

            img_thresholds = calibrate_normal_quantile_thresholds(val_scores, img_quantiles)
            pix_thresholds = calibrate_normal_quantile_thresholds(val_maps_res.ravel(), pix_quantiles)
            img_ranking = compute_ranking_metrics(y_dev, dev_scores)

            # Pixel AUROC & Pixel AP are threshold-free; Dice/IoU computed at val_normal p99 & p99.5
            pix_p99 = compute_pixel_metrics(gt_masks, dev_maps_orig, pix_thresholds["p99"])
            pix_p995 = compute_pixel_metrics(gt_masks, dev_maps_orig, pix_thresholds["p99.5"])

            run_tag = f"{max_side}px_coreset{int(round(ratio*100))}pct"
            per_img_infer_ms = round(((t_dev_feat + dev_nn_sec) / len(dev_df)) * 1000.0, 2)

            row_rec: dict[str, Any] = {
                "category": cat,
                "resolution_max_side": max_side,
                "resized_hw": f"{geom.resized_hw[0]}x{geom.resized_hw[1]}",
                "padded_hw": f"{geom.padded_hw[0]}x{geom.padded_hw[1]}",
                "feature_grid_hw": f"{grid_hw[0]}x{grid_hw[1]}",
                "patches_per_image": patches_per_img,
                "coreset_ratio": ratio,
                "raw_vectors": bank_info["raw_vectors"],
                "bank_vectors": bank_info["bank_vectors"],
                "embedding_dim": bank_info["embedding_dim"],
                "bank_memory_mb": bank_info["bank_memory_mb"],
                "gpu_peak_allocated_mb": peak_alloc_mb,
                "gpu_peak_reserved_mb": peak_res_mb,
                "train_feat_sec": t_tr_feat,
                "val_feat_sec": t_val_feat,
                "dev_feat_sec": t_dev_feat,
                "coreset_sec": coreset_sec,
                "val_nn_sec": val_nn_sec,
                "dev_nn_sec": dev_nn_sec,
                "dev_per_image_ms": per_img_infer_ms,
                "image_roc_auc": round(img_ranking["roc_auc"], 5),
                "image_average_precision": round(img_ranking["average_precision"], 5),
                "pixel_roc_auc": round(pix_p99["pixel_auroc"], 5),
                "pixel_average_precision": round(pix_p99["pixel_average_precision"], 5),
                "pix_p99_threshold": round(pix_thresholds["p99"], 5),
                "pix_p99_dice": round(pix_p99["dice"], 5),
                "pix_p99_iou": round(pix_p99["iou"], 5),
                "pix_p99.5_threshold": round(pix_thresholds["p99.5"], 5),
                "pix_p99.5_dice": round(pix_p995["dice"], 5),
                "pix_p99.5_iou": round(pix_p995["iou"], 5),
            }

            for qlbl, thr in img_thresholds.items():
                op = compute_operating_point_metrics(y_dev, dev_scores, thr)
                row_rec[f"{qlbl}_threshold"] = round(op["threshold"], 5)
                row_rec[f"{qlbl}_precision"] = round(op["precision"], 5)
                row_rec[f"{qlbl}_recall"] = round(op["recall"], 5)
                row_rec[f"{qlbl}_f1"] = round(op["f1"], 5)
                row_rec[f"{qlbl}_fpr"] = round(op["fpr"], 5)
                row_rec[f"{qlbl}_fnr"] = round(op["fnr"], 5)
                row_rec[f"{qlbl}_tn"] = op["tn"]
                row_rec[f"{qlbl}_fp"] = op["fp"]
                row_rec[f"{qlbl}_fn"] = op["fn"]
                row_rec[f"{qlbl}_tp"] = op["tp"]

            results_rows.append(row_rec)
            bank_meta_records.append(
                {
                    "run_tag": run_tag,
                    "memory_estimate": mem_est,
                    "bank_actual": bank_info,
                    "gpu_peak_allocated_mb": peak_alloc_mb,
                    "gpu_peak_reserved_mb": peak_res_mb,
                }
            )

            # Save compressed anomaly maps at resized resolution (compact & exact pre-upsample)
            dev_maps_res = dev_maps_pad[:, : geom.resized_hw[0], : geom.resized_hw[1]].astype(np.float16)
            np.savez_compressed(
                maps_dir / f"pcb2_{run_tag}_dev_maps.npz",
                maps_resized_fp16=dev_maps_res,
                filenames=dev_df["filename"].to_numpy(),
                image_scores=dev_scores,
            )

            for i_d, (_, drow) in enumerate(dev_df.iterrows()):
                all_score_rows.append(
                    {
                        "run_tag": run_tag,
                        "resolution_max_side": max_side,
                        "coreset_ratio": ratio,
                        "filename": drow["filename"],
                        "relative_image_path": drow["relative_image_path"],
                        "image_label": drow["image_label"],
                        "defect_labels": drow["defect_labels"],
                        "anomaly_score": round(float(dev_scores[i_d]), 6),
                        "p95_threshold": round(img_thresholds["p95"], 6),
                        "pred_at_p95": int(dev_scores[i_d] >= img_thresholds["p95"]),
                    }
                )

            LOGGER.info(
                "[%s] ImgAUC=%.4f ImgAP=%.4f | PixAUC=%.4f PixAP=%.4f | p95 R=%.2f FPR=%.2f F1=%.2f | p99.5 Dice=%.3f IoU=%.3f | GPU Peak=%.1fMB",
                run_tag,
                row_rec["image_roc_auc"],
                row_rec["image_average_precision"],
                row_rec["pixel_roc_auc"],
                row_rec["pixel_average_precision"],
                row_rec["p95_recall"],
                row_rec["p95_fpr"],
                row_rec["p95_f1"],
                row_rec["pix_p99.5_dice"],
                row_rec["pix_p99.5_iou"],
                peak_alloc_mb,
            )

            if best_score_bundle is None or (
                (row_rec["image_roc_auc"], row_rec["pixel_roc_auc"])
                > (best_score_bundle["img_auc"], best_score_bundle["pix_auc"])
            ):
                best_score_bundle = {
                    "run_tag": run_tag,
                    "img_auc": row_rec["image_roc_auc"],
                    "pix_auc": row_rec["pixel_roc_auc"],
                    "dev_scores": dev_scores,
                    "dev_maps_orig": dev_maps_orig,
                    "thr_p95": img_thresholds["p95"],
                }

            del detector
            gc.collect()
            torch.cuda.empty_cache()

        del x_train, x_val, x_dev
        gc.collect()
        torch.cuda.empty_cache()

    results_df = pd.DataFrame(results_rows)
    scores_df = pd.DataFrame(all_score_rows)
    results_df.to_csv(out_dir / "metrics_summary.csv", index=False)
    scores_df.to_csv(out_dir / "per_image_dev_scores.csv", index=False)

    assert best_score_bundle is not None
    overlay_figs = save_overlay_figure(
        PROJECT_ROOT,
        fig_dir,
        dev_df,
        best_score_bundle["dev_scores"],
        best_score_bundle["dev_maps_orig"],
        gt_masks,
        best_score_bundle["thr_p95"],
        best_score_bundle["run_tag"],
    )
    cmp_fig = save_comparison_figure(
        PROJECT_ROOT,
        fig_dir,
        results_df,
        PROJECT_ROOT / "artifacts/experiment_runs/phase_2a_classical/results_summary.csv",
    )

    _, peak_traced_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    total_sec = round(time.perf_counter() - t_all, 2)

    with open(out_dir / "memory_bank_metadata.json", "w", encoding="utf-8") as f:
        json.dump(bank_meta_records, f, indent=2)

    with open(out_dir / "metrics_summary.json", "w", encoding="utf-8") as f:
        json.dump(results_rows, f, indent=2)

    runtime_meta = {
        "experiment_name": cfg["experiment_name"],
        "seed": seed,
        "category": cat,
        "device": torch.cuda.get_device_name(device),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "final_test_accessed": False,
        "total_runtime_sec": total_sec,
        "peak_python_tracemalloc_mb": round(peak_traced_bytes / (1024.0 * 1024.0), 2),
        "best_run_tag": best_score_bundle["run_tag"],
        "generated_figures": overlay_figs + [cmp_fig],
    }
    with open(out_dir / "runtime_and_memory.json", "w", encoding="utf-8") as f:
        json.dump(runtime_meta, f, indent=2)

    LOGGER.info("Phase 2B1 PCB2 pilot complete in %.2fs", total_sec)
    return runtime_meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 2B1 PatchCore PCB2 pilot.")
    parser.add_argument("--config", type=Path, default=Path("configs/experiments/phase_2b1_patchcore_pcb2.yaml"))
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    cfg_path = args.config if args.config.is_absolute() else PROJECT_ROOT / args.config
    meta = run_pilot(cfg_path)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
