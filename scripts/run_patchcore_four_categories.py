"""Run Phase 2B2 Four-Category PatchCore Evaluation & Bounded Backbone Feasibility.

Enforces leakage-aware splits (train_core / val_normal / dev_validation only;
final_test strictly blocked). Supports:
  --mode feasibility     Run Task 2 JL benchmark + Task 5 PCB2 WideResNet50_2 study
  --mode four_category   Run Tasks 3, 4, 6, 7, 8, 10 across PCB1-PCB4 (ResNet18)
  --mode all             Run both sequentially
"""

from __future__ import annotations

import argparse
import ctypes
import gc
import hashlib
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
    chunked_nearest_neighbor_distances,
    estimate_memory_bank_bytes,
    greedy_kcenter_coreset,
    postprocess_patch_grid_to_orig,
)
from circuitsentry.data.splits import assert_partition_allowed, load_dev_partition_csv  # noqa: E402
from circuitsentry.evaluation.metrics import (  # noqa: E402
    compute_aupro,
    compute_operating_point_metrics,
    compute_pixel_metrics,
    compute_ranking_metrics,
    stratified_bootstrap_ci,
)
from circuitsentry.feature_extraction.patchcore import (  # noqa: E402
    WideResNet50_2FeatureExtractor,
    build_patchcore_extractor,
)
from circuitsentry.preprocessing.classical import load_rgb_image  # noqa: E402
from circuitsentry.preprocessing.patchcore import PreprocessGeometry, preprocess_for_patchcore  # noqa: E402

LOGGER = logging.getLogger("circuitsentry.run_patchcore_four_categories")


def get_available_ram_mb() -> float:
    """Return currently available physical RAM in MiB on Windows."""
    class MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_ulong),
            ("dwMemoryLoad", ctypes.c_ulong),
            ("ullTotalPhys", ctypes.c_ulonglong),
            ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong),
            ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong),
            ("ullAvailVirtual", ctypes.c_ulonglong),
            ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]

    m = MEMORYSTATUSEX()
    m.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return float(m.ullAvailPhys / (1024.0 * 1024.0))


def verify_consistent_geometry(geoms: list[PreprocessGeometry], label: str) -> PreprocessGeometry:
    """Confirm all images in a category share identical dimensions before batch stacking."""
    ref = geoms[0]
    for g in geoms[1:]:
        if g != ref:
            raise ValueError(f"Mixed image geometry within {label}: {ref} vs {g}")
    return ref


def extract_split_embeddings(
    project_root: Path,
    df: pd.DataFrame,
    extractor: torch.nn.Module,
    max_side: int,
    pad_multiple: int,
    batch_size: int,
    split_label: str,
) -> tuple[torch.Tensor, tuple[int, int], PreprocessGeometry, float]:
    """Extract float32 patch embeddings (stored on CPU to preserve VRAM)."""
    t0 = time.perf_counter()
    tensors: list[torch.Tensor] = []
    geoms: list[PreprocessGeometry] = []
    for _, row in df.iterrows():
        rgb = load_rgb_image(project_root / row["relative_image_path"])
        t_img, geom = preprocess_for_patchcore(rgb, max_side=max_side, pad_multiple=pad_multiple)
        tensors.append(t_img)
        geoms.append(geom)

    ref_geom = verify_consistent_geometry(geoms, split_label)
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
    return torch.cat(all_chunks, dim=0), grid_hw, ref_geom, elapsed


def load_binary_masks(project_root: Path, df: pd.DataFrame, orig_hw: tuple[int, int]) -> np.ndarray:
    """Load binary evaluation masks (raw > 0) in memory without altering original mask files."""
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


def run_jl_projection_benchmark(
    x_sample: torch.Tensor,
    proj_dim: int,
    coreset_ratio: float,
    seed: int,
    device: torch.device,
) -> dict[str, Any]:
    """Compare unprojected vs JL-projected greedy k-center runtime and full-space coverage."""
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    bank_unproj, idx_unproj = greedy_kcenter_coreset(
        x_sample, coreset_ratio=coreset_ratio, seed=seed, compute_device=device, proj_dim=None
    )
    if device.type == "cuda":
        torch.cuda.synchronize()
    t_unproj = round(time.perf_counter() - t0, 4)

    t1 = time.perf_counter()
    bank_proj, idx_proj = greedy_kcenter_coreset(
        x_sample, coreset_ratio=coreset_ratio, seed=seed, compute_device=device, proj_dim=proj_dim
    )
    if device.type == "cuda":
        torch.cuda.synchronize()
    t_proj = round(time.perf_counter() - t1, 4)

    # Determinism check
    _, idx_proj2 = greedy_kcenter_coreset(
        x_sample, coreset_ratio=coreset_ratio, seed=seed, compute_device=device, proj_dim=proj_dim
    )
    deterministic = bool(np.array_equal(idx_proj, idx_proj2))

    # Measure covering distance quality in ORIGINAL full-dimensional space
    x_gpu = x_sample.to(device, dtype=torch.float32)
    d_unproj = chunked_nearest_neighbor_distances(x_gpu, bank_unproj, chunk_size=4096).cpu().numpy()
    d_proj = chunked_nearest_neighbor_distances(x_gpu, bank_proj, chunk_size=4096).cpu().numpy()

    overlap = len(set(idx_unproj.tolist()) & set(idx_proj.tolist()))
    return {
        "sample_vectors": int(x_sample.shape[0]),
        "original_dim": int(x_sample.shape[1]),
        "projection_dim": int(proj_dim),
        "coreset_ratio": float(coreset_ratio),
        "selected_vectors": int(len(idx_proj)),
        "retained_bank_shape_unproj": list(bank_unproj.shape),
        "retained_bank_shape_proj": list(bank_proj.shape),
        "unproj_sec": t_unproj,
        "proj_sec": t_proj,
        "speedup_ratio": round(t_unproj / max(t_proj, 1e-6), 3),
        "deterministic": deterministic,
        "selected_index_overlap": overlap,
        "unproj_fullspace_cov_max": round(float(d_unproj.max()), 5),
        "proj_fullspace_cov_max": round(float(d_proj.max()), 5),
        "unproj_fullspace_cov_mean": round(float(d_unproj.mean()), 5),
        "proj_fullspace_cov_mean": round(float(d_proj.mean()), 5),
        "unproj_fullspace_cov_p95": round(float(np.percentile(d_unproj, 95.0)), 5),
        "proj_fullspace_cov_p95": round(float(np.percentile(d_proj, 95.0)), 5),
    }


def evaluate_detector_outputs(
    y_dev: np.ndarray,
    gt_masks: np.ndarray,
    val_nn: dict[str, Any],
    dev_nn: dict[str, Any],
    geom: PreprocessGeometry,
    img_quantiles: list[float],
    pix_quantiles: list[float],
    sigmas: list[float],
    smooth_after_crop: bool,
    aupro_fpr_limit: float,
    aupro_num_thresholds: int,
    n_boot: int,
    seed: int,
    reweight_variants: list[bool],
    reweight_neighbors: int,
) -> dict[str, Any]:
    """Compute image metrics (both reweight modes), localization sweeps, and bootstrap CIs."""
    image_results: list[dict[str, Any]] = []
    boot_results: dict[str, Any] = {}
    score_bundles: dict[str, dict[str, Any]] = {}

    for rw_flag in reweight_variants:
        v_scores = val_nn["reweighted_scores"] if rw_flag else val_nn["raw_scores"]
        d_scores = dev_nn["reweighted_scores"] if rw_flag else dev_nn["raw_scores"]
        img_thr = calibrate_normal_quantile_thresholds(v_scores, img_quantiles)
        img_rank = compute_ranking_metrics(y_dev, d_scores)
        boot = stratified_bootstrap_ci(y_dev, d_scores, n_boot=n_boot, seed=seed)
        rw_label = f"reweight_b{reweight_neighbors}" if rw_flag else "raw_max"

        rec: dict[str, Any] = {
            "reweighting_enabled": bool(rw_flag),
            "scoring_mode": rw_label,
            "image_roc_auc": round(img_rank["roc_auc"], 5),
            "image_auc_ci95_low": round(boot["roc_auc"]["ci95_low"], 5),
            "image_auc_ci95_high": round(boot["roc_auc"]["ci95_high"], 5),
            "image_average_precision": round(img_rank["average_precision"], 5),
            "image_ap_ci95_low": round(boot["average_precision"]["ci95_low"], 5),
            "image_ap_ci95_high": round(boot["average_precision"]["ci95_high"], 5),
            "val_score_mean": round(float(v_scores.mean()), 5),
            "val_score_std": round(float(v_scores.std()), 5),
        }
        for qlbl, thr in img_thr.items():
            op = compute_operating_point_metrics(y_dev, d_scores, thr)
            rec[f"{qlbl}_threshold"] = round(op["threshold"], 5)
            rec[f"{qlbl}_precision"] = round(op["precision"], 5)
            rec[f"{qlbl}_recall"] = round(op["recall"], 5)
            rec[f"{qlbl}_f1"] = round(op["f1"], 5)
            rec[f"{qlbl}_fpr"] = round(op["fpr"], 5)
            rec[f"{qlbl}_fnr"] = round(op["fnr"], 5)
            rec[f"{qlbl}_tn"] = op["tn"]
            rec[f"{qlbl}_fp"] = op["fp"]
            rec[f"{qlbl}_fn"] = op["fn"]
            rec[f"{qlbl}_tp"] = op["tp"]
        image_results.append(rec)
        boot_results[rw_label] = boot
        score_bundles[rw_label] = {"dev_scores": d_scores, "thresholds": img_thr}

    loc_results: list[dict[str, Any]] = []
    primary_dev_maps: np.ndarray | None = None
    for sigma in sigmas:
        t_p0 = time.perf_counter()
        val_orig = postprocess_patch_grid_to_orig(
            val_nn["patch_grid"],
            padded_hw=geom.padded_hw,
            resized_hw=geom.resized_hw,
            orig_hw=geom.orig_hw,
            gaussian_sigma=sigma,
            smooth_after_crop=smooth_after_crop,
        )
        dev_orig = postprocess_patch_grid_to_orig(
            dev_nn["patch_grid"],
            padded_hw=geom.padded_hw,
            resized_hw=geom.resized_hw,
            orig_hw=geom.orig_hw,
            gaussian_sigma=sigma,
            smooth_after_crop=smooth_after_crop,
        )
        pix_thr = calibrate_normal_quantile_thresholds(val_orig.ravel(), pix_quantiles)
        p99_m = compute_pixel_metrics(gt_masks, dev_orig, pix_thr["p99"])
        # Compute Dice/IoU at p99.5 without repeating O(N log N) ROC/AP over 60M pixels
        pred995 = dev_orig >= pix_thr["p99.5"]
        gt_bin = gt_masks > 0
        tp995 = int(np.sum(pred995 & gt_bin))
        fp995 = int(np.sum(pred995 & (~gt_bin)))
        fn995 = int(np.sum((~pred995) & gt_bin))
        dice995 = float((2.0 * tp995) / (2 * tp995 + fp995 + fn995)) if (2 * tp995 + fp995 + fn995) > 0 else 0.0
        iou995 = float(tp995 / (tp995 + fp995 + fn995)) if (tp995 + fp995 + fn995) > 0 else 0.0

        aupro = compute_aupro(
            gt_masks,
            dev_orig,
            fpr_limit=aupro_fpr_limit,
            num_thresholds=aupro_num_thresholds,
        )
        loc_rec = {
            "gaussian_sigma": float(sigma),
            "smooth_after_crop": bool(smooth_after_crop),
            "interpolation": "bilinear",
            "eval_hw": f"{geom.orig_hw[0]}x{geom.orig_hw[1]}",
            "pixel_auroc": round(p99_m["pixel_auroc"], 5),
            "pixel_average_precision": round(p99_m["pixel_average_precision"], 5),
            "aupro_0.30": round(aupro, 5),
            "pix_p99_threshold": round(pix_thr["p99"], 5),
            "pix_p99_dice": round(p99_m["dice"], 5),
            "pix_p99_iou": round(p99_m["iou"], 5),
            "pix_p99.5_threshold": round(pix_thr["p99.5"], 5),
            "pix_p99.5_dice": round(dice995, 5),
            "pix_p99.5_iou": round(iou995, 5),
            "loc_eval_sec": round(time.perf_counter() - t_p0, 2),
        }
        loc_results.append(loc_rec)
        if abs(sigma - max(sigmas)) < 1e-6:
            primary_dev_maps = dev_orig

    return {
        "image_results": image_results,
        "bootstrap_cis": boot_results,
        "score_bundles": score_bundles,
        "loc_results": loc_results,
        "primary_dev_maps": primary_dev_maps,
    }


def run_feasibility_and_jl(cfg: dict[str, Any], out_dir: Path, device: torch.device) -> dict[str, Any]:
    """Execute Task 2 JL benchmark and Task 5 WideResNet50_2 bounded feasibility on PCB2."""
    LOGGER.info("Starting Task 2 (JL benchmark) & Task 5 (WideResNet50_2 feasibility)...")
    split_dir_rel = Path(cfg["splits"]["split_dir"])
    seed = int(cfg["random_seed"])
    pad_multiple = int(cfg["preprocessing"]["pad_multiple"])
    batch_size = int(cfg["backbone"]["batch_size"])
    proj_dim = int(cfg["patchcore"]["projection_dim"])

    # 1. Task 2 JL projection benchmark on PCB1 384px 10,000-vector subset
    jl_cfg = cfg["jl_benchmark"]
    jl_cat = str(jl_cfg["category"])
    jl_df = load_dev_partition_csv(PROJECT_ROOT, split_dir_rel, "train_core", [jl_cat])
    r18_ext = build_patchcore_extractor("resnet18", device=device, pool_kernel_size=3)
    x_sub, _, _, _ = extract_split_embeddings(
        PROJECT_ROOT, jl_df.iloc[:10], r18_ext, max_side=384, pad_multiple=pad_multiple, batch_size=batch_size, split_label="jl_ref"
    )
    x_ref = x_sub[: int(jl_cfg["sample_vectors"])].contiguous()
    jl_bench = run_jl_projection_benchmark(
        x_sample=x_ref,
        proj_dim=proj_dim,
        coreset_ratio=float(jl_cfg["coreset_ratio"]),
        seed=seed,
        device=device,
    )
    del x_sub, x_ref
    gc.collect()
    torch.cuda.empty_cache()

    # 2. Task 5 WideResNet50_2 smoke test
    torch.cuda.reset_peak_memory_stats(device)
    wrn_ext = WideResNet50_2FeatureExtractor(device=device, pool_kernel_size=3)
    # Locate cached weight file for exact sha256 verification
    hub_dir = Path(torch.hub.get_dir()) / "checkpoints"
    wrn_weight_file = next(hub_dir.glob("wide_resnet50_2-*.pth"), None)
    wrn_sha256 = None
    wrn_bytes = None
    if wrn_weight_file and wrn_weight_file.is_file():
        wrn_bytes = int(wrn_weight_file.stat().st_size)
        wrn_sha256 = hashlib.sha256(wrn_weight_file.read_bytes()).hexdigest()

    synth_x = torch.randn(2, 3, 256, 256, dtype=torch.float32)
    f2_s, f3_s = wrn_ext.forward_feature_maps(synth_x)
    patches_s, grid_s = wrn_ext.extract_patch_embeddings(synth_x)
    torch.cuda.synchronize()
    smoke_info = {
        "backbone": "wide_resnet50_2",
        "weights": "Wide_ResNet50_2_Weights.IMAGENET1K_V1",
        "weights_url": wrn_ext.weights_url,
        "weights_bytes": wrn_bytes,
        "weights_sha256": wrn_sha256,
        "trainable_params": sum(p.numel() for p in wrn_ext.parameters() if p.requires_grad),
        "synth_input_shape": [2, 3, 256, 256],
        "layer2_shape": list(f2_s.shape),
        "layer3_shape": list(f3_s.shape),
        "patch_grid_hw": list(grid_s),
        "embedding_dim": int(wrn_ext.embedding_dim),
        "outputs_finite": bool(torch.isfinite(patches_s).all().item()),
        "smoke_peak_alloc_mb": round(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0), 2),
        "smoke_peak_reserved_mb": round(torch.cuda.max_memory_reserved(device) / (1024.0 * 1024.0), 2),
    }

    # 3. Controlled PCB2 backbone comparison at 256px (ResNet18 vs WideResNet50_2, 1% coreset)
    bf_cfg = cfg["backbone_feasibility"]
    cat = str(bf_cfg["category"])
    ratio = float(bf_cfg["coreset_ratio"])
    train_df = load_dev_partition_csv(PROJECT_ROOT, split_dir_rel, "train_core", [cat])
    val_df = load_dev_partition_csv(PROJECT_ROOT, split_dir_rel, "val_normal", [cat])
    dev_df = load_dev_partition_csv(PROJECT_ROOT, split_dir_rel, "dev_validation", [cat])
    y_dev = (dev_df["image_label"] == "anomaly").astype(int).to_numpy()
    orig_hw_sample = load_rgb_image(PROJECT_ROOT / dev_df.iloc[0]["relative_image_path"]).shape[:2]
    gt_masks = load_binary_masks(PROJECT_ROOT, dev_df, orig_hw_sample)

    backbone_comparisons: list[dict[str, Any]] = []
    resolution_records: dict[str, Any] = {}

    for max_side in [int(r) for r in bf_cfg["resolutions_max_side"]]:
        # Pre-check RAM/VRAM estimate for WideResNet50_2
        sample_rgb = load_rgb_image(PROJECT_ROOT / dev_df.iloc[0]["relative_image_path"])
        _, sample_geom = preprocess_for_patchcore(sample_rgb, max_side=max_side, pad_multiple=pad_multiple)
        patches_per_img = (sample_geom.padded_hw[0] // 8) * (sample_geom.padded_hw[1] // 8)
        wrn_est = estimate_memory_bank_bytes(
            num_images=len(train_df),
            patches_per_image=patches_per_img,
            embedding_dim=wrn_ext.embedding_dim,
            coreset_ratio=ratio,
            projection_dim=proj_dim,
        )
        avail_ram_mb = get_available_ram_mb()
        max_raw_allowed = avail_ram_mb * float(bf_cfg["max_raw_bank_ram_fraction"])

        if max_side == 384 and wrn_est["raw_memory_mb"] > max_raw_allowed:
            resolution_records[f"{max_side}px_wide_resnet50_2"] = {
                "status": "SKIPPED_MEMORY_GUARD",
                "reason": (
                    f"Estimated raw bank ({wrn_est['raw_memory_mb']} MB) exceeds "
                    f"{bf_cfg['max_raw_bank_ram_fraction']*100:.0f}% of currently available RAM "
                    f"({avail_ram_mb:.1f} MB) and exceeds single-shot GPU VRAM (8,151 MB)."
                ),
                "memory_estimate": wrn_est,
                "available_ram_mb": round(avail_ram_mb, 1),
            }
            LOGGER.warning("Safe memory guard skipped 384px WideResNet50_2: %s", resolution_records[f"{max_side}px_wide_resnet50_2"]["reason"])
            continue

        for bname, ext in [("resnet18", r18_ext), ("wide_resnet50_2", wrn_ext)]:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)

            x_tr, ghw, geom, t_tr = extract_split_embeddings(
                PROJECT_ROOT, train_df, ext, max_side, pad_multiple, batch_size, f"{cat}_{bname}_tr"
            )
            x_va, _, _, t_va = extract_split_embeddings(
                PROJECT_ROOT, val_df, ext, max_side, pad_multiple, batch_size, f"{cat}_{bname}_va"
            )
            x_dv, _, _, t_dv = extract_split_embeddings(
                PROJECT_ROOT, dev_df, ext, max_side, pad_multiple, batch_size, f"{cat}_{bname}_dv"
            )
            pc_cfg = PatchCoreConfig(
                coreset_ratio=ratio,
                seed=seed,
                nn_chunk_size=int(cfg["patchcore"]["nn_chunk_size"]),
                gaussian_sigma=float(cfg["patchcore"]["primary_sigma"]),
                projection_dim=proj_dim,
                reweighting_enabled=False,
                reweight_neighbors=int(cfg["patchcore"]["reweight_neighbors"]),
            )
            det = PatchCoreDetector(pc_cfg, device=device)
            t_cs = time.perf_counter()
            b_info = det.fit_memory_bank(x_tr)
            torch.cuda.synchronize()
            coreset_sec = round(time.perf_counter() - t_cs, 3)

            t_nn = time.perf_counter()
            val_nn = det.predict_patch_nn(x_va, len(val_df), ghw)
            dev_nn = det.predict_patch_nn(x_dv, len(dev_df), ghw)
            torch.cuda.synchronize()
            nn_sec = round(time.perf_counter() - t_nn, 3)

            peak_alloc = round(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0), 2)
            peak_res = round(torch.cuda.max_memory_reserved(device) / (1024.0 * 1024.0), 2)

            ev = evaluate_detector_outputs(
                y_dev=y_dev,
                gt_masks=gt_masks,
                val_nn=val_nn,
                dev_nn=dev_nn,
                geom=geom,
                img_quantiles=[float(q) for q in cfg["calibration"]["image_quantiles"]],
                pix_quantiles=[float(q) for q in cfg["calibration"]["pixel_quantiles"]],
                sigmas=[float(cfg["patchcore"]["primary_sigma"])],
                smooth_after_crop=True,
                aupro_fpr_limit=float(cfg["calibration"]["aupro_fpr_limit"]),
                aupro_num_thresholds=int(cfg["calibration"]["aupro_num_thresholds"]),
                n_boot=int(cfg["calibration"]["bootstrap_replicates"]),
                seed=seed,
                reweight_variants=[False, True],
                reweight_neighbors=int(cfg["patchcore"]["reweight_neighbors"]),
            )
            for im_r in ev["image_results"]:
                loc_r = ev["loc_results"][0]
                backbone_comparisons.append({
                    "category": cat,
                    "resolution_max_side": max_side,
                    "backbone": bname,
                    "embedding_dim": ext.embedding_dim,
                    "coreset_ratio": ratio,
                    "bank_vectors": b_info["bank_vectors"],
                    "bank_memory_mb": b_info["bank_memory_mb"],
                    "gpu_peak_allocated_mb": peak_alloc,
                    "gpu_peak_reserved_mb": peak_res,
                    "feat_sec": round(t_tr + t_va + t_dv, 2),
                    "coreset_sec": coreset_sec,
                    "nn_sec": nn_sec,
                    **im_r,
                    **{k: loc_r[k] for k in ("pixel_auroc", "pixel_average_precision", "aupro_0.30", "pix_p99.5_dice", "pix_p99.5_iou")},
                })

            del x_tr, x_va, x_dv, det, val_nn, dev_nn
            gc.collect()
            torch.cuda.empty_cache()

    del wrn_ext, r18_ext
    gc.collect()
    torch.cuda.empty_cache()

    out_payload = {
        "jl_benchmark": jl_bench,
        "wide_resnet50_2_smoke_test": smoke_info,
        "backbone_comparisons": backbone_comparisons,
        "resolution_records": resolution_records,
    }
    with open(out_dir / "feasibility_and_jl_benchmark.json", "w", encoding="utf-8") as f:
        json.dump(out_payload, f, indent=2)
    pd.DataFrame(backbone_comparisons).to_csv(out_dir / "backbone_feasibility_pcb2.csv", index=False)
    LOGGER.info("Task 2 & Task 5 complete. JL speedup=%.2fx", jl_bench["speedup_ratio"])
    return out_payload


def save_four_category_overlays(
    project_root: Path,
    fig_dir: Path,
    overlay_samples: list[dict[str, Any]],
) -> str:
    """Create a compact 4-row representative localization montage across PCB1-PCB4 (384px 1% sigma=4)."""
    fig, axes = plt.subplots(len(overlay_samples), 3, figsize=(13.5, 3.2 * len(overlay_samples)))
    for r_idx, item in enumerate(overlay_samples):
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
            f"PatchCore 384px 1% (sigma=4.0, post-crop)\nraw_max={item['score']:.3f} vs p95={item['p95']:.3f}",
            fontsize=8.5,
        )
        norm_map = np.clip((amap_s - vmin) / max(vmax - vmin, 1e-6), 0.0, 1.0)
        heat_bgr = cv2.applyColorMap((norm_map * 255).astype(np.uint8), cv2.COLORMAP_JET)
        heat_rgb = cv2.cvtColor(heat_bgr, cv2.COLOR_BGR2RGB)
        blended = np.clip(0.55 * rgb_s.astype(np.float32) + 0.45 * heat_rgb.astype(np.float32), 0, 255).astype(np.uint8)
        axes[r_idx, 2].imshow(blended)
        axes[r_idx, 2].set_title("Anomaly Overlay", fontsize=8.5)
        for c in range(3):
            axes[r_idx, c].axis("off")

    fig.suptitle("Phase 2B2 Four-Category PatchCore Localization Examples (PCB1-PCB4, dev_validation)", fontsize=12)
    plt.tight_layout()
    out_p = fig_dir / "four_category_patchcore_overlays.png"
    fig.savefig(out_p, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return out_p.relative_to(project_root).as_posix()


def save_classical_vs_patchcore_chart(
    project_root: Path,
    fig_dir: Path,
    primary_df: pd.DataFrame,
    classical_csv: Path,
) -> str:
    """Plot per-category PatchCore 1%/5% vs Best Classical Phase 2A Image ROC AUC."""
    cats = ["pcb1", "pcb2", "pcb3", "pcb4"]
    cls_aucs: list[float] = []
    if classical_csv.is_file():
        cdf = pd.read_csv(classical_csv)
        for c in cats:
            cls_aucs.append(float(cdf[cdf["category"] == c]["roc_auc"].max()))
    else:
        cls_aucs = [0.0] * 4

    p1 = [float(primary_df[(primary_df["category"] == c) & (primary_df["coreset_ratio"] == 0.01)]["image_roc_auc"].iloc[0]) for c in cats]
    p5 = [float(primary_df[(primary_df["category"] == c) & (primary_df["coreset_ratio"] == 0.05)]["image_roc_auc"].iloc[0]) for c in cats]

    x = np.arange(len(cats))
    w = 0.26
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    b0 = ax.bar(x - w, cls_aucs, width=w, label="Phase 2A Best Classical", color="#7f7f7f")
    b1 = ax.bar(x, p1, width=w, label="Phase 2B2 PatchCore 1% (JL)", color="#2ca02c")
    b2 = ax.bar(x + w, p5, width=w, label="Phase 2B2 PatchCore 5% (JL)", color="#1f77b4")
    ax.set_xticks(x)
    ax.set_xticklabels([c.upper() for c in cats], fontsize=10)
    ax.set_ylim(0.75, 1.05)
    ax.set_ylabel("Image-Level ROC AUC (dev_validation)")
    ax.set_title("Phase 2B2 PatchCore (ResNet18 384px, Raw Max) vs. Best Classical Baseline")
    ax.legend(loc="lower right")
    for bars in (b0, b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2.0, h + 0.004, f"{h:.3f}", ha="center", va="bottom", fontsize=8)
    plt.tight_layout()
    out_p = fig_dir / "four_category_patchcore_vs_classical.png"
    fig.savefig(out_p, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return out_p.relative_to(project_root).as_posix()


def run_four_category_resnet18(cfg: dict[str, Any], out_dir: Path, fig_dir: Path, device: torch.device) -> dict[str, Any]:
    """Run all 8 primary ResNet18 experiments + reweighting & localization ablations sequentially."""
    split_cfg = cfg["splits"]
    for key in ("train_partition", "val_partition", "eval_partition"):
        assert_partition_allowed(str(split_cfg[key]))

    seed = int(cfg["random_seed"])
    split_dir_rel = Path(split_cfg["split_dir"])
    categories = [str(c) for c in split_cfg["categories"]]
    max_side = int(cfg["preprocessing"]["resolution_max_side"])
    pad_multiple = int(cfg["preprocessing"]["pad_multiple"])
    batch_size = int(cfg["backbone"]["batch_size"])
    pc_cfg = cfg["patchcore"]
    proj_dim = int(pc_cfg["projection_dim"]) if pc_cfg["projection_enabled"] else None
    coreset_ratios = [float(r) for r in pc_cfg["coreset_ratios"]]
    sigmas = [float(s) for s in pc_cfg["localization_sigmas"]]
    primary_sigma = float(pc_cfg["primary_sigma"])
    reweight_variants = [bool(v) for v in pc_cfg["reweighting_variants"]]
    reweight_neighbors = int(pc_cfg["reweight_neighbors"])
    smooth_after_crop = bool(pc_cfg["smooth_after_crop"])
    cal_cfg = cfg["calibration"]
    img_quantiles = [float(q) for q in cal_cfg["image_quantiles"]]
    pix_quantiles = [float(q) for q in cal_cfg["pixel_quantiles"]]

    maps_dir = out_dir / "anomaly_maps"
    maps_dir.mkdir(parents=True, exist_ok=True)

    extractor = build_patchcore_extractor("resnet18", device=device, pool_kernel_size=int(cfg["backbone"]["pool_kernel_size"]))

    image_rows: list[dict[str, Any]] = []
    loc_rows: list[dict[str, Any]] = []
    bank_meta_rows: list[dict[str, Any]] = []
    dev_score_rows: list[dict[str, Any]] = []
    boot_all: dict[str, Any] = {}
    overlay_samples: list[dict[str, Any]] = []

    for cat in categories:
        LOGGER.info("=== Processing category: %s ===", cat)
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
        patches_per_img = ghw[0] * ghw[1]

        for ratio in coreset_ratios:
            ratio_pct = int(round(ratio * 100))
            mem_est = estimate_memory_bank_bytes(
                num_images=len(train_df),
                patches_per_image=patches_per_img,
                embedding_dim=extractor.embedding_dim,
                coreset_ratio=ratio,
                projection_dim=proj_dim,
            )
            torch.cuda.reset_peak_memory_stats(device)

            det_cfg = PatchCoreConfig(
                coreset_ratio=ratio,
                seed=seed,
                nn_chunk_size=int(pc_cfg["nn_chunk_size"]),
                gaussian_sigma=primary_sigma,
                projection_dim=proj_dim,
                reweighting_enabled=False,
                reweight_neighbors=reweight_neighbors,
            )
            det = PatchCoreDetector(det_cfg, device=device)

            t0_cs = time.perf_counter()
            bank_info = det.fit_memory_bank(x_tr)
            torch.cuda.synchronize()
            coreset_sec = round(time.perf_counter() - t0_cs, 3)

            t0_nn_va = time.perf_counter()
            val_nn = det.predict_patch_nn(x_va, len(val_df), ghw)
            torch.cuda.synchronize()
            val_nn_sec = round(time.perf_counter() - t0_nn_va, 3)

            t0_nn_dv = time.perf_counter()
            dev_nn = det.predict_patch_nn(x_dv, len(dev_df), ghw)
            torch.cuda.synchronize()
            dev_nn_sec = round(time.perf_counter() - t0_nn_dv, 3)

            peak_alloc = round(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0), 2)
            peak_res = round(torch.cuda.max_memory_reserved(device) / (1024.0 * 1024.0), 2)
            per_img_ms = round(((t_dv_feat + dev_nn_sec) / len(dev_df)) * 1000.0, 2)

            ev = evaluate_detector_outputs(
                y_dev=y_dev,
                gt_masks=gt_masks,
                val_nn=val_nn,
                dev_nn=dev_nn,
                geom=geom,
                img_quantiles=img_quantiles,
                pix_quantiles=pix_quantiles,
                sigmas=sigmas,
                smooth_after_crop=smooth_after_crop,
                aupro_fpr_limit=float(cal_cfg["aupro_fpr_limit"]),
                aupro_num_thresholds=int(cal_cfg["aupro_num_thresholds"]),
                n_boot=int(cal_cfg["bootstrap_replicates"]),
                seed=seed,
                reweight_variants=reweight_variants,
                reweight_neighbors=reweight_neighbors,
            )

            primary_loc = next(r for r in ev["loc_results"] if abs(r["gaussian_sigma"] - primary_sigma) < 1e-6)
            for im_r in ev["image_results"]:
                image_rows.append({
                    "category": cat,
                    "resolution_max_side": max_side,
                    "orig_hw": f"{geom.orig_hw[0]}x{geom.orig_hw[1]}",
                    "resized_hw": f"{geom.resized_hw[0]}x{geom.resized_hw[1]}",
                    "padded_hw": f"{geom.padded_hw[0]}x{geom.padded_hw[1]}",
                    "feature_grid_hw": f"{ghw[0]}x{ghw[1]}",
                    "coreset_ratio": ratio,
                    "projection_dim": proj_dim,
                    "raw_vectors": bank_info["raw_vectors"],
                    "bank_vectors": bank_info["bank_vectors"],
                    "embedding_dim": bank_info["embedding_dim"],
                    "bank_memory_mb": bank_info["bank_memory_mb"],
                    "gpu_peak_allocated_mb": peak_alloc,
                    "gpu_peak_reserved_mb": peak_res,
                    "train_feat_sec": t_tr_feat,
                    "val_feat_sec": t_va_feat,
                    "dev_feat_sec": t_dv_feat,
                    "coreset_sec": coreset_sec,
                    "val_nn_sec": val_nn_sec,
                    "dev_nn_sec": dev_nn_sec,
                    "dev_per_image_ms": per_img_ms,
                    **im_r,
                    "primary_sigma": primary_sigma,
                    "pixel_auroc": primary_loc["pixel_auroc"],
                    "pixel_average_precision": primary_loc["pixel_average_precision"],
                    "aupro_0.30": primary_loc["aupro_0.30"],
                    "pix_p99.5_dice": primary_loc["pix_p99.5_dice"],
                    "pix_p99.5_iou": primary_loc["pix_p99.5_iou"],
                })

            for lr in ev["loc_results"]:
                loc_rows.append({
                    "category": cat,
                    "coreset_ratio": ratio,
                    "projection_dim": proj_dim,
                    **lr,
                })

            bank_meta_rows.append({
                "category": cat,
                "coreset_ratio": ratio,
                "memory_estimate": mem_est,
                "bank_actual": bank_info,
                "gpu_peak_allocated_mb": peak_alloc,
                "gpu_peak_reserved_mb": peak_res,
                "coreset_sec": coreset_sec,
            })
            boot_all[f"{cat}_coreset{ratio_pct}pct"] = ev["bootstrap_cis"]

            # Save per-image dev scores for both raw_max and reweight_b9
            for mode_lbl, sb in ev["score_bundles"].items():
                p95_thr = sb["thresholds"]["p95"]
                for i_d, (_, drow) in enumerate(dev_df.iterrows()):
                    sc = float(sb["dev_scores"][i_d])
                    dev_score_rows.append({
                        "category": cat,
                        "coreset_ratio": ratio,
                        "scoring_mode": mode_lbl,
                        "filename": drow["filename"],
                        "relative_image_path": drow["relative_image_path"],
                        "image_label": drow["image_label"],
                        "defect_labels": drow["defect_labels"],
                        "anomaly_score": round(sc, 6),
                        "p95_threshold": round(p95_thr, 6),
                        "pred_at_p95": int(sc >= p95_thr),
                    })

            # Save compact fp16 dev maps at resized scale (pickle-free str filenames)
            assert ev["primary_dev_maps"] is not None
            dev_maps_res = np.stack(
                [cv2.resize(m, (geom.resized_hw[1], geom.resized_hw[0]), interpolation=cv2.INTER_AREA) for m in ev["primary_dev_maps"]],
                axis=0,
            ).astype(np.float16)
            np.savez_compressed(
                maps_dir / f"{cat}_384px_coreset{ratio_pct}pct_sigma{int(primary_sigma)}_dev_maps.npz",
                maps_resized_fp16=dev_maps_res,
                filenames=dev_df["filename"].to_numpy(dtype=str),
                raw_scores=ev["score_bundles"]["raw_max"]["dev_scores"],
                reweighted_scores=ev["score_bundles"][f"reweight_b{reweight_neighbors}"]["dev_scores"],
            )

            if ratio_pct == 1:
                anom_idx = np.where(y_dev == 1)[0]
                raw_s = ev["score_bundles"]["raw_max"]["dev_scores"]
                med_idx = int(anom_idx[np.argsort(raw_s[anom_idx])[len(anom_idx) // 2]])
                row_m = dev_df.iloc[med_idx]
                overlay_samples.append({
                    "category": cat,
                    "filename": row_m["filename"],
                    "relative_image_path": row_m["relative_image_path"],
                    "defect_labels": row_m["defect_labels"],
                    "amap": ev["primary_dev_maps"][med_idx],
                    "gt_mask": gt_masks[med_idx],
                    "score": float(raw_s[med_idx]),
                    "p95": float(ev["score_bundles"]["raw_max"]["thresholds"]["p95"]),
                })

            LOGGER.info(
                "[%s c=%d%%] RawAUC=%.4f RW9AUC=%.4f | PixAUC=%.4f PixAP=%.4f AUPRO=%.4f | coreset=%.2fs peak=%.1fMB",
                cat,
                ratio_pct,
                ev["image_results"][0]["image_roc_auc"],
                ev["image_results"][1]["image_roc_auc"],
                primary_loc["pixel_auroc"],
                primary_loc["pixel_average_precision"],
                primary_loc["aupro_0.30"],
                coreset_sec,
                peak_alloc,
            )

            del det, val_nn, dev_nn, ev
            gc.collect()
            torch.cuda.empty_cache()

        del x_tr, x_va, x_dv
        gc.collect()
        torch.cuda.empty_cache()

    del extractor
    gc.collect()
    torch.cuda.empty_cache()

    image_df = pd.DataFrame(image_rows)
    loc_df = pd.DataFrame(loc_rows)
    scores_df = pd.DataFrame(dev_score_rows)

    # Macro-average summary grouped by coreset_ratio and scoring_mode
    macro_cols = [
        "image_roc_auc", "image_average_precision",
        "p95_precision", "p95_recall", "p95_f1", "p95_fpr",
        "p97.5_f1", "p99_f1",
        "pixel_auroc", "pixel_average_precision", "aupro_0.30", "pix_p99.5_dice", "pix_p99.5_iou",
        "coreset_sec", "dev_per_image_ms", "bank_memory_mb",
    ]
    macro_df = image_df.groupby(["coreset_ratio", "scoring_mode"], as_index=False)[macro_cols].mean().round(5)

    image_df.to_csv(out_dir / "per_category_metrics.csv", index=False)
    macro_df.to_csv(out_dir / "macro_average_metrics.csv", index=False)
    loc_df.to_csv(out_dir / "localization_diagnostics.csv", index=False)
    scores_df.to_csv(out_dir / "per_image_dev_scores.csv", index=False)

    with open(out_dir / "memory_bank_metadata.json", "w", encoding="utf-8") as f:
        json.dump(bank_meta_rows, f, indent=2)
    with open(out_dir / "bootstrap_confidence_intervals.json", "w", encoding="utf-8") as f:
        json.dump(boot_all, f, indent=2)

    raw_primary_df = image_df[image_df["scoring_mode"] == "raw_max"]
    fig_ov = save_four_category_overlays(PROJECT_ROOT, fig_dir, overlay_samples)
    fig_cmp = save_classical_vs_patchcore_chart(
        PROJECT_ROOT,
        fig_dir,
        raw_primary_df,
        PROJECT_ROOT / "artifacts/experiment_runs/phase_2a_classical/results_summary.csv",
    )

    return {
        "n_categories": len(categories),
        "n_primary_image_rows": len(image_df),
        "n_localization_rows": len(loc_df),
        "generated_figures": [fig_ov, fig_cmp],
        "macro_summary": macro_df.to_dict(orient="records"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 2B2 Four-Category PatchCore evaluation.")
    parser.add_argument("--config", type=Path, default=Path("configs/experiments/phase_2b2_patchcore_four_category.yaml"))
    parser.add_argument("--mode", choices=["feasibility", "four_category", "all"], default="all")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    cfg_path = args.config if args.config.is_absolute() else PROJECT_ROOT / args.config
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))

    for key in ("train_partition", "val_partition", "eval_partition"):
        assert_partition_allowed(str(cfg["splits"][key]))

    out_dir = PROJECT_ROOT / cfg["outputs"]["artifacts_dir"]
    fig_dir = PROJECT_ROOT / cfg["outputs"]["figures_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config_snapshot.yaml").write_text(cfg_path.read_text(encoding="utf-8"), encoding="utf-8")

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("CUDA GPU required for Phase 2B2 experiments.")

    t0 = time.perf_counter()
    tracemalloc.start()
    summary: dict[str, Any] = {
        "experiment_name": cfg["experiment_name"],
        "mode": args.mode,
        "seed": int(cfg["random_seed"]),
        "device": torch.cuda.get_device_name(device),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "final_test_accessed": False,
    }

    if args.mode in ("feasibility", "all"):
        summary["feasibility"] = run_feasibility_and_jl(cfg, out_dir=out_dir, device=device)

    if args.mode in ("four_category", "all"):
        summary["four_category"] = run_four_category_resnet18(cfg, out_dir=out_dir, fig_dir=fig_dir, device=device)

    _, peak_traced_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    summary["total_runtime_sec"] = round(time.perf_counter() - t0, 2)
    summary["peak_python_tracemalloc_mb"] = round(peak_traced_bytes / (1024.0 * 1024.0), 2)

    with open(out_dir / f"runtime_and_memory_{args.mode}.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps({"mode": args.mode, "total_runtime_sec": summary["total_runtime_sec"], "peak_ram_mb": summary["peak_python_tracemalloc_mb"]}, indent=2))


if __name__ == "__main__":
    main()
