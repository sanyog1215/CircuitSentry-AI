"""Reproducible Exploratory Data Analysis (EDA) for VisA PCB1-PCB4.

Reads image and mask records strictly from the Phase 1A manifest without
modifying raw files or official split assignments. Produces deterministic
statistical summaries, multi-class mask metrics, perceptual near-duplicate
candidate rankings, and labeled inspection contact sheets.
"""

from __future__ import annotations

import argparse
import collections
import json
import logging
from pathlib import Path
from typing import Any

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from skimage.metrics import structural_similarity as ssim

LOGGER = logging.getLogger("circuitsentry.eda_visa_pcb")

# Official Amazon Science VisA defect ID mapping (from utils/id2class.py)
ID2CLASS_MAP: dict[str, dict[int, str]] = {
    "pcb1": {0: "BACKGROUND", 1: "Bent", 2: "Melt", 3: "Scratch", 4: "Missing"},
    "pcb2": {0: "BACKGROUND", 1: "Bent", 2: "Melt", 3: "Scratch", 4: "Missing"},
    "pcb3": {0: "BACKGROUND", 1: "Bent", 2: "Melt", 3: "Scratch", 4: "Missing"},
    "pcb4": {
        0: "BACKGROUND",
        1: "Burnt",
        2: "Scratch",
        3: "Missing",
        4: "Damage",
        5: "Extra",
        6: "Wrong Place",
        7: "Dirt",
    },
}

# Deterministic palette for multi-class mask overlays (ID 0..7)
DEFECT_COLORS_RGB: dict[int, tuple[int, int, int]] = {
    0: (0, 0, 0),
    1: (230, 25, 75),    # Red
    2: (255, 225, 25),   # Yellow
    3: (0, 130, 200),    # Blue
    4: (60, 180, 75),    # Green
    5: (245, 130, 48),   # Orange
    6: (145, 30, 180),   # Purple
    7: (70, 240, 240),   # Cyan
}


def resolve_project_root() -> Path:
    """Resolve repository root relative to this script."""
    return Path(__file__).resolve().parent.parent


def load_and_validate_manifest(
    project_root: Path,
    manifest_rel_path: Path,
    categories: list[str] | None = None,
) -> tuple[pd.DataFrame, list[dict[str, str]]]:
    """Load manifest CSV, filter categories, and validate image/mask pairing."""
    manifest_path = (
        manifest_rel_path
        if manifest_rel_path.is_absolute()
        else project_root / manifest_rel_path
    )
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest file not found: {manifest_path}")

    df = pd.read_csv(manifest_path, keep_default_na=False)
    required_cols = {
        "category",
        "filename",
        "relative_source_path",
        "relative_mask_path",
        "image_label",
        "annotation_label",
        "official_split",
        "width",
        "height",
        "color_mode",
        "file_size_bytes",
    }
    missing_cols = required_cols - set(df.columns)
    if missing_cols:
        raise ValueError(f"Manifest missing required columns: {sorted(missing_cols)}")

    if categories:
        norm_cats = [c.lower() for c in categories]
        df = df[df["category"].str.lower().isin(norm_cats)].copy()
        if df.empty:
            raise ValueError(f"No records matched requested categories: {categories}")

    valid_rows: list[int] = []
    skipped_records: list[dict[str, str]] = []

    for idx, row in df.iterrows():
        src_path = project_root / row["relative_source_path"]
        if not src_path.is_file():
            msg = f"Missing source image: {row['relative_source_path']}"
            LOGGER.error(msg)
            skipped_records.append({"relative_source_path": row["relative_source_path"], "reason": msg})
            continue

        mask_rel = row["relative_mask_path"]
        if row["image_label"] == "anomaly":
            if not mask_rel or not (project_root / mask_rel).is_file():
                msg = f"Missing anomaly mask for {row['relative_source_path']}: {mask_rel}"
                LOGGER.error(msg)
                skipped_records.append({"relative_source_path": row["relative_source_path"], "reason": msg})
                continue
        elif mask_rel:
            msg = f"Unexpected mask on normal image {row['relative_source_path']}: {mask_rel}"
            LOGGER.warning(msg)
            skipped_records.append({"relative_source_path": row["relative_source_path"], "reason": msg})
            continue

        valid_rows.append(idx)

    return df.loc[valid_rows].reset_index(drop=True), skipped_records


def compute_dhash(gray: np.ndarray, hash_size: int = 8) -> int:
    """Compute 64-bit difference hash (dHash) from grayscale image."""
    resized = cv2.resize(gray, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
    diff = resized[:, 1:] > resized[:, :-1]
    bits = diff.flatten()
    val = 0
    for b in bits:
        val = (val << 1) | int(b)
    return val


def compute_phash(gray: np.ndarray, hash_size: int = 8, highfreq_factor: int = 4) -> int:
    """Compute 64-bit DCT perceptual hash (pHash) from grayscale image."""
    img_size = hash_size * highfreq_factor
    resized = cv2.resize(gray, (img_size, img_size), interpolation=cv2.INTER_AREA).astype(np.float32)
    dct = cv2.dct(resized)
    dct_low = dct[:hash_size, :hash_size]
    # Exclude DC coefficient [0, 0] when computing median threshold
    ac_vals = dct_low.flatten()[1:]
    med = float(np.median(ac_vals))
    bits = (dct_low.flatten() > med)
    val = 0
    for b in bits:
        val = (val << 1) | int(b)
    return val


def hamming_distance_64(a: int, b: int) -> int:
    """Compute Hamming distance between two 64-bit integer hashes."""
    return (a ^ b).bit_count()


def analyze_images_and_masks(
    project_root: Path,
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Compute per-image quality stats, category pixel moments, and multi-class mask stats."""
    image_records: list[dict[str, Any]] = []
    mask_component_records: list[dict[str, Any]] = []
    skipped_runtime: list[dict[str, str]] = []

    # Exact pooled RGB & grayscale histogram accumulators per category (uint8 [0..255])
    rgb_hist: dict[str, np.ndarray] = collections.defaultdict(lambda: np.zeros((3, 256), dtype=np.int64))
    bins_u8 = np.arange(256, dtype=np.float64)
    bins_u8_sq = np.square(bins_u8)

    # Also track per-image hashes and small grayscale thumbnails for near-duplicate search
    perceptual_cache: list[dict[str, Any]] = []

    total_rows = len(df)
    for row_num, (_, row) in enumerate(df.iterrows(), start=1):
        if row_num % 1000 == 0 or row_num == total_rows:
            LOGGER.info("Processed %d / %d images...", row_num, total_rows)
        cat = str(row["category"])
        src_path = project_root / row["relative_source_path"]
        mask_rel = str(row["relative_mask_path"])

        try:
            with Image.open(src_path) as im:
                rgb_arr = np.asarray(im.convert("RGB"), dtype=np.uint8)
        except Exception as exc:
            LOGGER.error("Failed to read image %s: %s", row["relative_source_path"], exc)
            skipped_runtime.append({"relative_source_path": row["relative_source_path"], "reason": str(exc)})
            continue

        h, w, _ = rgb_arr.shape
        n_pix = h * w

        # Exact channel histograms & per-image RGB means via uint8 bincount
        rgb_means = np.empty(3, dtype=np.float64)
        for ch in range(3):
            hc = np.bincount(rgb_arr[:, :, ch].ravel(), minlength=256)
            rgb_hist[cat][ch] += hc
            rgb_means[ch] = float((hc @ bins_u8) / n_pix)

        # Grayscale luminance (BT.601 via OpenCV RGB->GRAY) via uint8 histogram
        gray = cv2.cvtColor(rgb_arr, cv2.COLOR_RGB2GRAY)
        g_hist = np.bincount(gray.ravel(), minlength=256)
        lum_mean = float((g_hist @ bins_u8) / n_pix)
        lum_var = float(max(0.0, (g_hist @ bins_u8_sq) / n_pix - lum_mean * lum_mean))
        lum_std = float(np.sqrt(lum_var))
        cdf = np.cumsum(g_hist)
        p05 = float(np.searchsorted(cdf, 0.05 * n_pix))
        p50 = float(np.searchsorted(cdf, 0.50 * n_pix))
        p95 = float(np.searchsorted(cdf, 0.95 * n_pix))
        dark_frac = float(g_hist[:6].sum() / n_pix)
        bright_frac = float(g_hist[250:].sum() / n_pix)

        # Sharpness / focus proxy: variance of 3x3 Laplacian on grayscale
        lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())

        # Perceptual hashes + 128x128 grayscale thumbnail for similarity cross-check
        dhash_val = compute_dhash(gray)
        phash_val = compute_phash(gray)
        thumb128 = cv2.resize(gray, (128, 128), interpolation=cv2.INTER_AREA)

        perceptual_cache.append(
            {
                "category": cat,
                "filename": row["filename"],
                "relative_source_path": row["relative_source_path"],
                "official_split": row["official_split"],
                "image_label": row["image_label"],
                "annotation_label": row["annotation_label"],
                "dhash": dhash_val,
                "phash": phash_val,
                "thumb128": thumb128,
            }
        )

        # Mask analysis for anomalous images
        total_fg_pixels = 0
        total_fg_frac = 0.0
        fg_component_count = 0
        fg_bbox_w = 0
        fg_bbox_h = 0
        fg_bbox_area = 0
        distinct_defect_ids: list[int] = []

        if mask_rel:
            mask_path = project_root / mask_rel
            try:
                with Image.open(mask_path) as m_im:
                    mask_arr = np.asarray(m_im)
            except Exception as exc:
                LOGGER.error("Failed to read mask %s: %s", mask_rel, exc)
                skipped_runtime.append({"relative_source_path": mask_rel, "reason": str(exc)})
                continue

            if mask_arr.shape != (h, w):
                LOGGER.warning("Mask/image shape mismatch %s: %s vs (%d, %d)", mask_rel, mask_arr.shape, h, w)

            fg_bin = (mask_arr > 0).astype(np.uint8)
            total_fg_pixels = int(fg_bin.sum())
            total_fg_frac = float(total_fg_pixels / n_pix)

            n_cc, _, stats_cc, _ = cv2.connectedComponentsWithStats(fg_bin, connectivity=8)
            fg_component_count = max(0, int(n_cc - 1))
            if total_fg_pixels > 0:
                ys, xs = np.nonzero(fg_bin)
                fg_bbox_w = int(xs.max() - xs.min() + 1)
                fg_bbox_h = int(ys.max() - ys.min() + 1)
                fg_bbox_area = fg_bbox_w * fg_bbox_h

            uniq_ids = [int(v) for v in np.unique(mask_arr) if int(v) != 0]
            distinct_defect_ids = sorted(uniq_ids)

            id_map = ID2CLASS_MAP[cat]
            for did in distinct_defect_ids:
                cls_bin = (mask_arr == did).astype(np.uint8)
                cls_pix = int(cls_bin.sum())
                cls_n_cc, _, cls_stats, _ = cv2.connectedComponentsWithStats(cls_bin, connectivity=8)
                comp_count = max(0, int(cls_n_cc - 1))
                for comp_idx in range(1, cls_n_cc):
                    x_c, y_c, w_c, h_c, area_c = cls_stats[comp_idx]
                    mask_component_records.append(
                        {
                            "category": cat,
                            "filename": row["filename"],
                            "relative_source_path": row["relative_source_path"],
                            "relative_mask_path": mask_rel,
                            "official_split": row["official_split"],
                            "defect_id": did,
                            "defect_name": id_map.get(did, f"UNKNOWN_{did}"),
                            "component_index": comp_idx,
                            "component_area_pixels": int(area_c),
                            "component_area_fraction": float(area_c / n_pix),
                            "bbox_x": int(x_c),
                            "bbox_y": int(y_c),
                            "bbox_width": int(w_c),
                            "bbox_height": int(h_c),
                            "image_defect_pixels_for_id": cls_pix,
                            "image_defect_fraction_for_id": float(cls_pix / n_pix),
                            "image_defect_components_for_id": comp_count,
                        }
                    )

        image_records.append(
            {
                "category": cat,
                "filename": row["filename"],
                "relative_source_path": row["relative_source_path"],
                "relative_mask_path": mask_rel,
                "image_label": row["image_label"],
                "annotation_label": row["annotation_label"],
                "official_split": row["official_split"],
                "width": w,
                "height": h,
                "aspect_ratio": round(w / h, 6),
                "color_mode": row["color_mode"],
                "file_size_bytes": int(row["file_size_bytes"]),
                "rgb_mean_r": float(rgb_means[0]),
                "rgb_mean_g": float(rgb_means[1]),
                "rgb_mean_b": float(rgb_means[2]),
                "lum_mean": lum_mean,
                "lum_std": lum_std,
                "lum_p05": float(p05),
                "lum_p50": float(p50),
                "lum_p95": float(p95),
                "lum_range_p95_p05": float(p95 - p05),
                "dark_clip_frac": dark_frac,
                "bright_clip_frac": bright_frac,
                "laplacian_var": lap_var,
                "fg_pixels": total_fg_pixels,
                "total_pixels": n_pix,
                "fg_area_fraction": total_fg_frac,
                "fg_connected_components": fg_component_count,
                "fg_bbox_width": fg_bbox_w,
                "fg_bbox_height": fg_bbox_h,
                "fg_bbox_area": fg_bbox_area,
                "num_defect_classes": len(distinct_defect_ids),
                "defect_ids": ",".join(str(x) for x in distinct_defect_ids),
            }
        )

    # Pooled RGB moments per category & combined from exact channel histograms
    rgb_moments: dict[str, dict[str, list[float]]] = {}
    tot_hist = np.zeros((3, 256), dtype=np.int64)
    for cat in sorted(rgb_hist.keys()):
        h_mat = rgb_hist[cat]
        tot_hist += h_mat
        n = int(h_mat[0].sum())
        mean = (h_mat @ bins_u8) / n
        var = np.maximum(0.0, ((h_mat @ bins_u8_sq) / n) - np.square(mean))
        std = np.sqrt(var)
        rgb_moments[cat] = {
            "mean_255": [round(float(x), 4) for x in mean],
            "std_255": [round(float(x), 4) for x in std],
            "mean_01": [round(float(x / 255.0), 6) for x in mean],
            "std_01": [round(float(x / 255.0), 6) for x in std],
        }

    tot_pix = int(tot_hist[0].sum())
    if tot_pix > 0:
        g_mean = (tot_hist @ bins_u8) / tot_pix
        g_std = np.sqrt(np.maximum(0.0, ((tot_hist @ bins_u8_sq) / tot_pix) - np.square(g_mean)))
        rgb_moments["combined"] = {
            "mean_255": [round(float(x), 4) for x in g_mean],
            "std_255": [round(float(x), 4) for x in g_std],
            "mean_01": [round(float(x / 255.0), 6) for x in g_mean],
            "std_01": [round(float(x / 255.0), 6) for x in g_std],
        }

    return (
        pd.DataFrame(image_records),
        pd.DataFrame(mask_component_records),
        {
            "rgb_moments": rgb_moments,
            "perceptual_cache": perceptual_cache,
            "skipped_runtime": skipped_runtime,
        },
    )


def find_near_duplicate_candidates(
    perceptual_cache: list[dict[str, Any]],
    top_k_cross_split: int = 10,
    top_k_within_split: int = 5,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Rank perceptual near-duplicate candidates within each PCB category.

    Prioritizes train-vs-test pairs first, then inspects within-split pairs.
    Computes dHash Hamming distance, pHash Hamming distance, 128x128 grayscale
    mean absolute difference (MAD), and 128x128 SSIM on top candidates so
    true near-duplicates can be separated from naturally similar PCB layouts.
    """
    by_cat: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for item in perceptual_cache:
        by_cat[item["category"]].append(item)

    candidate_rows: list[dict[str, Any]] = []
    stats_summary: dict[str, Any] = {}

    for cat in sorted(by_cat.keys()):
        items = by_cat[cat]
        train_items = [x for x in items if x["official_split"] == "train"]
        test_items = [x for x in items if x["official_split"] == "test"]

        # Score all train x test pairs by dHash & pHash Hamming distance
        cross_pairs: list[tuple[int, int, int, int, int]] = []
        for i, a in enumerate(train_items):
            for j, b in enumerate(test_items):
                dh = hamming_distance_64(a["dhash"], b["dhash"])
                ph = hamming_distance_64(a["phash"], b["phash"])
                cross_pairs.append((dh + ph, dh, ph, i, j))

        cross_pairs.sort(key=lambda t: (t[0], t[1], t[2]))
        dh_vals = np.array([t[1] for t in cross_pairs], dtype=np.int32)
        ph_vals = np.array([t[2] for t in cross_pairs], dtype=np.int32)

        # Also score top closest pairs by 128x128 SSIM and MAD (top 60 by hash sum)
        enriched_cross = []
        for _, dh, ph, i, j in cross_pairs[:60]:
            a = train_items[i]
            b = test_items[j]
            mad = float(np.abs(a["thumb128"].astype(np.float32) - b["thumb128"].astype(np.float32)).mean())
            ssim_val = float(ssim(a["thumb128"], b["thumb128"], data_range=255))
            enriched_cross.append((ssim_val, mad, dh, ph, a, b))

        # Sort by highest SSIM (strongest pixel-level structural similarity)
        enriched_cross.sort(key=lambda x: (-x[0], x[1]))
        for rank, (ssim_val, mad, dh, ph, a, b) in enumerate(enriched_cross[:top_k_cross_split], start=1):
            candidate_rows.append(
                {
                    "category": cat,
                    "pair_scope": "cross_split_train_test",
                    "rank": rank,
                    "image_a_path": a["relative_source_path"],
                    "image_a_split": a["official_split"],
                    "image_a_label": a["annotation_label"],
                    "image_b_path": b["relative_source_path"],
                    "image_b_split": b["official_split"],
                    "image_b_label": b["annotation_label"],
                    "dhash_hamming": dh,
                    "phash_hamming": ph,
                    "gray128_mad": round(mad, 3),
                    "gray128_ssim": round(ssim_val, 5),
                }
            )

        # Also find closest within-split pairs (sampled/full on hash)
        within_pairs: list[tuple[int, int, int, int, int]] = []
        n_items = len(items)
        for i in range(n_items):
            a = items[i]
            for j in range(i + 1, n_items):
                b = items[j]
                if a["official_split"] != b["official_split"]:
                    continue
                dh = hamming_distance_64(a["dhash"], b["dhash"])
                ph = hamming_distance_64(a["phash"], b["phash"])
                within_pairs.append((dh + ph, dh, ph, i, j))
        within_pairs.sort(key=lambda t: (t[0], t[1], t[2]))

        enriched_within = []
        for _, dh, ph, i, j in within_pairs[:40]:
            a = items[i]
            b = items[j]
            mad = float(np.abs(a["thumb128"].astype(np.float32) - b["thumb128"].astype(np.float32)).mean())
            ssim_val = float(ssim(a["thumb128"], b["thumb128"], data_range=255))
            enriched_within.append((ssim_val, mad, dh, ph, a, b))
        enriched_within.sort(key=lambda x: (-x[0], x[1]))
        for rank, (ssim_val, mad, dh, ph, a, b) in enumerate(enriched_within[:top_k_within_split], start=1):
            candidate_rows.append(
                {
                    "category": cat,
                    "pair_scope": f"within_split_{a['official_split']}",
                    "rank": rank,
                    "image_a_path": a["relative_source_path"],
                    "image_a_split": a["official_split"],
                    "image_a_label": a["annotation_label"],
                    "image_b_path": b["relative_source_path"],
                    "image_b_split": b["official_split"],
                    "image_b_label": b["annotation_label"],
                    "dhash_hamming": dh,
                    "phash_hamming": ph,
                    "gray128_mad": round(mad, 3),
                    "gray128_ssim": round(ssim_val, 5),
                }
            )

        stats_summary[cat] = {
            "cross_split_pair_count": len(cross_pairs),
            "cross_dhash_min": int(dh_vals.min()) if len(dh_vals) else None,
            "cross_dhash_median": float(np.median(dh_vals)) if len(dh_vals) else None,
            "cross_dhash_le_5_count": int((dh_vals <= 5).sum()),
            "cross_phash_min": int(ph_vals.min()) if len(ph_vals) else None,
            "cross_phash_median": float(np.median(ph_vals)) if len(ph_vals) else None,
            "cross_phash_le_5_count": int((ph_vals <= 5).sum()),
            "cross_top_ssim": round(enriched_cross[0][0], 5) if enriched_cross else None,
            "cross_top_mad": round(enriched_cross[0][1], 3) if enriched_cross else None,
            "within_top_ssim": round(enriched_within[0][0], 5) if enriched_within else None,
            "within_top_mad": round(enriched_within[0][1], 3) if enriched_within else None,
        }

    return pd.DataFrame(candidate_rows), stats_summary


def build_summary_tables(
    img_df: pd.DataFrame,
    comp_df: pd.DataFrame,
    rgb_moments: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build per-category/combined dataset stats and per-defect-class mask stats."""
    cat_rows = []
    groups = [(c, img_df[img_df["category"] == c]) for c in sorted(img_df["category"].unique())]
    groups.append(("combined", img_df))

    for name, sub in groups:
        mom = rgb_moments.get(name, {})
        norm_sub = sub[sub["image_label"] == "normal"]
        anom_sub = sub[sub["image_label"] == "anomaly"]
        dims = sub.apply(lambda r: f"{r['width']}x{r['height']}", axis=1).value_counts().to_dict()
        cat_rows.append(
            {
                "category": name,
                "total_images": int(len(sub)),
                "normal_images": int(len(norm_sub)),
                "anomaly_images": int(len(anom_sub)),
                "train_images": int((sub["official_split"] == "train").sum()),
                "test_images": int((sub["official_split"] == "test").sum()),
                "dimensions_counts": json.dumps(dims),
                "aspect_ratio_min": round(float(sub["aspect_ratio"].min()), 4),
                "aspect_ratio_max": round(float(sub["aspect_ratio"].max()), 4),
                "file_size_kb_min": round(float(sub["file_size_bytes"].min() / 1024.0), 2),
                "file_size_kb_median": round(float(sub["file_size_bytes"].median() / 1024.0), 2),
                "file_size_kb_max": round(float(sub["file_size_bytes"].max() / 1024.0), 2),
                "file_size_mb_total": round(float(sub["file_size_bytes"].sum() / (1024.0 * 1024.0)), 2),
                "color_modes": ",".join(sorted(sub["color_mode"].unique())),
                "rgb_mean_255": json.dumps(mom.get("mean_255", [])),
                "rgb_std_255": json.dumps(mom.get("std_255", [])),
                "lum_mean_avg": round(float(sub["lum_mean"].mean()), 2),
                "lum_mean_std": round(float(sub["lum_mean"].std()), 2),
                "lum_p05_avg": round(float(sub["lum_p05"].mean()), 2),
                "lum_p50_avg": round(float(sub["lum_p50"].mean()), 2),
                "lum_p95_avg": round(float(sub["lum_p95"].mean()), 2),
                "contrast_lum_std_avg": round(float(sub["lum_std"].mean()), 2),
                "contrast_p95_p05_avg": round(float(sub["lum_range_p95_p05"].mean()), 2),
                "laplacian_var_min": round(float(sub["laplacian_var"].min()), 2),
                "laplacian_var_median": round(float(sub["laplacian_var"].median()), 2),
                "laplacian_var_max": round(float(sub["laplacian_var"].max()), 2),
                "laplacian_var_normal_median": round(float(norm_sub["laplacian_var"].median()), 2) if len(norm_sub) else None,
                "laplacian_var_anomaly_median": round(float(anom_sub["laplacian_var"].median()), 2) if len(anom_sub) else None,
            }
        )

    # Defect-class mask statistics
    defect_rows = []
    for cat in sorted(img_df["category"].unique()):
        cat_imgs = img_df[img_df["category"] == cat]
        total_mask_pixels_cat = int(cat_imgs[cat_imgs["image_label"] == "anomaly"]["total_pixels"].sum())
        cat_comp = comp_df[comp_df["category"] == cat]
        for did, dname in sorted(ID2CLASS_MAP[cat].items()):
            if did == 0:
                continue
            sub_c = cat_comp[cat_comp["defect_id"] == did]
            if sub_c.empty:
                defect_rows.append(
                    {
                        "category": cat,
                        "defect_id": did,
                        "defect_name": dname,
                        "affected_images": 0,
                        "nonzero_mask_pixels": 0,
                        "total_anomaly_mask_pixels": total_mask_pixels_cat,
                        "category_pixel_fraction": 0.0,
                        "img_area_frac_min": 0.0,
                        "img_area_frac_median": 0.0,
                        "img_area_frac_max": 0.0,
                        "connected_components_total": 0,
                        "comp_bbox_w_median": 0,
                        "comp_bbox_h_median": 0,
                        "comp_bbox_w_max": 0,
                        "comp_bbox_h_max": 0,
                    }
                )
                continue

            per_img = sub_c.drop_duplicates(subset=["relative_source_path"])
            nz_pix = int(per_img["image_defect_pixels_for_id"].sum())
            defect_rows.append(
                {
                    "category": cat,
                    "defect_id": did,
                    "defect_name": dname,
                    "affected_images": int(len(per_img)),
                    "nonzero_mask_pixels": nz_pix,
                    "total_anomaly_mask_pixels": total_mask_pixels_cat,
                    "category_pixel_fraction": round(nz_pix / total_mask_pixels_cat, 6),
                    "img_area_frac_min": round(float(per_img["image_defect_fraction_for_id"].min()), 6),
                    "img_area_frac_median": round(float(per_img["image_defect_fraction_for_id"].median()), 6),
                    "img_area_frac_max": round(float(per_img["image_defect_fraction_for_id"].max()), 6),
                    "connected_components_total": int(len(sub_c)),
                    "comp_bbox_w_median": int(sub_c["bbox_width"].median()),
                    "comp_bbox_h_median": int(sub_c["bbox_height"].median()),
                    "comp_bbox_w_max": int(sub_c["bbox_width"].max()),
                    "comp_bbox_h_max": int(sub_c["bbox_height"].max()),
                }
            )

    return pd.DataFrame(cat_rows), pd.DataFrame(defect_rows)


def colorize_multiclass_mask(mask: np.ndarray) -> np.ndarray:
    """Map multi-class mask IDs (0..7) to RGB visualization colors."""
    h, w = mask.shape
    out = np.zeros((h, w, 3), dtype=np.uint8)
    for did, color in DEFECT_COLORS_RGB.items():
        if did == 0:
            continue
        out[mask == did] = color
    return out


def overlay_mask_on_rgb(rgb: np.ndarray, mask: np.ndarray, alpha: float = 0.55) -> np.ndarray:
    """Create semi-transparent overlay of multi-class mask onto RGB image."""
    color_mask = colorize_multiclass_mask(mask)
    fg = mask > 0
    blended = rgb.copy().astype(np.float32)
    blended[fg] = (1.0 - alpha) * blended[fg] + alpha * color_mask[fg].astype(np.float32)
    return np.clip(blended, 0, 255).astype(np.uint8)


def load_display_rgb(path: Path, max_w: int = 560) -> np.ndarray:
    """Load RGB image resized strictly for compact contact-sheet display."""
    with Image.open(path) as im:
        rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
    h, w = rgb.shape[:2]
    if w > max_w:
        scale = max_w / w
        rgb = cv2.resize(rgb, (max_w, int(round(h * scale))), interpolation=cv2.INTER_AREA)
    return rgb


def load_display_mask(path: Path, target_hw: tuple[int, int]) -> np.ndarray:
    """Load raw multi-class mask resized via nearest-neighbor for display only."""
    with Image.open(path) as im:
        arr = np.asarray(im)
    th, tw = target_hw
    if arr.shape != (th, tw):
        arr = cv2.resize(arr, (tw, th), interpolation=cv2.INTER_NEAREST)
    return arr


def generate_contact_sheets(
    project_root: Path,
    figures_dir: Path,
    img_df: pd.DataFrame,
    cand_df: pd.DataFrame,
    seed: int,
) -> list[str]:
    """Generate deterministic labeled contact sheets and summary charts."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    saved_files: list[str] = []

    # 1. Normal vs Anomalous overview across PCB1-PCB4 (4 rows x 4 cols: 2 Normal, 2 Anomaly)
    cats = sorted(img_df["category"].unique())
    fig, axes = plt.subplots(len(cats), 4, figsize=(18, 3.6 * len(cats)))
    if len(cats) == 1:
        axes = np.expand_dims(axes, axis=0)
    for r_idx, cat in enumerate(cats):
        sub_norm = img_df[(img_df["category"] == cat) & (img_df["image_label"] == "normal")]
        sub_anom = img_df[(img_df["category"] == cat) & (img_df["image_label"] == "anomaly")]
        norm_idx = rng.choice(sub_norm.index.to_numpy(), size=min(2, len(sub_norm)), replace=False)
        anom_idx = rng.choice(sub_anom.index.to_numpy(), size=min(2, len(sub_anom)), replace=False)
        chosen = list(norm_idx) + list(anom_idx)
        for c_idx, idx_val in enumerate(chosen):
            row = img_df.loc[idx_val]
            rgb = load_display_rgb(project_root / row["relative_source_path"], max_w=480)
            if row["relative_mask_path"]:
                m_disp = load_display_mask(project_root / row["relative_mask_path"], rgb.shape[:2])
                disp = overlay_mask_on_rgb(rgb, m_disp, alpha=0.5)
            else:
                disp = rgb
            ax = axes[r_idx, c_idx]
            ax.imshow(disp)
            ax.set_title(
                f"{cat} | {row['official_split']} | {row['filename']}\nlabel: {row['annotation_label']}",
                fontsize=9,
            )
            ax.axis("off")
    fig.suptitle(f"VisA PCB1-PCB4: Representative Normal vs. Anomalous Samples (seed={seed})", fontsize=13)
    plt.tight_layout()
    p_overview = figures_dir / "pcb_normal_vs_anomaly_overview.png"
    fig.savefig(p_overview, dpi=140, bbox_inches="tight")
    plt.close(fig)
    saved_files.append(p_overview.relative_to(project_root).as_posix())

    # 2. Per-category defect ID contact sheets (Original | Multi-Class Mask | Overlay)
    for cat in cats:
        id_map = ID2CLASS_MAP[cat]
        sub_anom = img_df[(img_df["category"] == cat) & (img_df["image_label"] == "anomaly")]
        selected_rows = []
        used_paths: set[str] = set()
        for did in sorted(k for k in id_map if k != 0):
            matches = sub_anom[
                sub_anom["defect_ids"].apply(lambda s: str(did) in s.split(",") if s else False)
            ]
            unused = matches[~matches["relative_source_path"].isin(used_paths)]
            pool = unused if not unused.empty else matches
            if not pool.empty:
                pick_idx = int(rng.choice(pool.index.to_numpy(), size=1, replace=False)[0])
                row = img_df.loc[pick_idx]
                used_paths.add(row["relative_source_path"])
                selected_rows.append((did, id_map[did], row))

        n_rows = len(selected_rows)
        fig, axes = plt.subplots(n_rows, 3, figsize=(14, 3.3 * n_rows))
        if n_rows == 1:
            axes = np.expand_dims(axes, axis=0)
        for r_idx, (did, dname, row) in enumerate(selected_rows):
            rgb = load_display_rgb(project_root / row["relative_source_path"], max_w=480)
            m_disp = load_display_mask(project_root / row["relative_mask_path"], rgb.shape[:2])
            mask_col = colorize_multiclass_mask(m_disp)
            ov = overlay_mask_on_rgb(rgb, m_disp, alpha=0.55)

            axes[r_idx, 0].imshow(rgb)
            axes[r_idx, 0].set_title(
                f"{cat} | {row['official_split']} | {row['filename']}\nDefect ID {did} ({dname}) | {row['annotation_label']}",
                fontsize=8.5,
            )
            axes[r_idx, 1].imshow(mask_col)
            axes[r_idx, 1].set_title(
                f"Original Multi-Class Mask (IDs: {row['defect_ids']})",
                fontsize=8.5,
            )
            axes[r_idx, 2].imshow(ov)
            axes[r_idx, 2].set_title(
                f"Overlay (fg_area={row['fg_area_fraction']*100:.3f}%, CCs={row['fg_connected_components']})",
                fontsize=8.5,
            )
            for c_idx in range(3):
                axes[r_idx, c_idx].axis("off")

        patches = [
            mpatches.Patch(color=np.array(DEFECT_COLORS_RGB[k]) / 255.0, label=f"ID {k}: {v}")
            for k, v in sorted(id_map.items())
            if k != 0
        ]
        fig.legend(handles=patches, loc="lower center", ncol=min(4, len(patches)), fontsize=8.5)
        fig.suptitle(f"{cat.upper()} — Representative Defect IDs, Multi-Class Masks & Overlays (seed={seed})", fontsize=12)
        plt.tight_layout(rect=[0, 0.04, 1, 0.97])
        p_cat = figures_dir / f"{cat}_defect_examples.png"
        fig.savefig(p_cat, dpi=140, bbox_inches="tight")
        plt.close(fig)
        saved_files.append(p_cat.relative_to(project_root).as_posix())

    # 3. Edge cases sheet: smallest, largest, multi-class, most fragmented
    anom_all = img_df[img_df["image_label"] == "anomaly"]
    edge_picks = [
        ("Smallest Defect Area", anom_all.sort_values("fg_area_fraction", ascending=True).iloc[0]),
        ("Largest Defect Area", anom_all.sort_values("fg_area_fraction", ascending=False).iloc[0]),
        ("Most Connected Components", anom_all.sort_values("fg_connected_components", ascending=False).iloc[0]),
        ("Most Defect Classes", anom_all.sort_values(["num_defect_classes", "fg_area_fraction"], ascending=[False, False]).iloc[0]),
    ]
    fig, axes = plt.subplots(len(edge_picks), 3, figsize=(14, 3.4 * len(edge_picks)))
    for r_idx, (title_tag, row) in enumerate(edge_picks):
        rgb = load_display_rgb(project_root / row["relative_source_path"], max_w=480)
        m_disp = load_display_mask(project_root / row["relative_mask_path"], rgb.shape[:2])
        axes[r_idx, 0].imshow(rgb)
        axes[r_idx, 0].set_title(
            f"{title_tag}\n{row['category']} | {row['official_split']} | {row['filename']} | {row['annotation_label']}",
            fontsize=8.5,
        )
        axes[r_idx, 1].imshow(colorize_multiclass_mask(m_disp))
        axes[r_idx, 1].set_title(f"Mask IDs: {row['defect_ids']} | bbox={row['fg_bbox_width']}x{row['fg_bbox_height']}", fontsize=8.5)
        axes[r_idx, 2].imshow(overlay_mask_on_rgb(rgb, m_disp, alpha=0.6))
        axes[r_idx, 2].set_title(
            f"area={row['fg_area_fraction']*100:.4f}% ({row['fg_pixels']} px), CCs={row['fg_connected_components']}",
            fontsize=8.5,
        )
        for c_idx in range(3):
            axes[r_idx, c_idx].axis("off")
    fig.suptitle("VisA PCB1-PCB4 — Extreme & Notable Mask Geometry Cases", fontsize=12)
    plt.tight_layout()
    p_edge = figures_dir / "pcb_edge_cases.png"
    fig.savefig(p_edge, dpi=140, bbox_inches="tight")
    plt.close(fig)
    saved_files.append(p_edge.relative_to(project_root).as_posix())

    # 4. Near-duplicate candidate pairs (top 1 cross-split pair per category)
    cross_top = cand_df[(cand_df["pair_scope"] == "cross_split_train_test") & (cand_df["rank"] <= 2)]
    if not cross_top.empty:
        # Show top 1 cross-split pair per category (4 rows x 3 cols: Train | Test | Abs Diff)
        top1 = cross_top[cross_top["rank"] == 1].reset_index(drop=True)
        fig, axes = plt.subplots(len(top1), 3, figsize=(14, 3.4 * len(top1)))
        if len(top1) == 1:
            axes = np.expand_dims(axes, axis=0)
        for r_idx, crow in top1.iterrows():
            rgb_a = load_display_rgb(project_root / crow["image_a_path"], max_w=480)
            rgb_b = load_display_rgb(project_root / crow["image_b_path"], max_w=480)
            if rgb_b.shape != rgb_a.shape:
                rgb_b = cv2.resize(rgb_b, (rgb_a.shape[1], rgb_a.shape[0]), interpolation=cv2.INTER_AREA)
            diff_vis = np.clip(np.abs(rgb_a.astype(np.int16) - rgb_b.astype(np.int16)) * 3, 0, 255).astype(np.uint8)
            axes[r_idx, 0].imshow(rgb_a)
            axes[r_idx, 0].set_title(
                f"{crow['category']} | {crow['image_a_split']} | {Path(crow['image_a_path']).name}\nlabel: {crow['image_a_label']}",
                fontsize=8.5,
            )
            axes[r_idx, 1].imshow(rgb_b)
            axes[r_idx, 1].set_title(
                f"{crow['category']} | {crow['image_b_split']} | {Path(crow['image_b_path']).name}\nlabel: {crow['image_b_label']}",
                fontsize=8.5,
            )
            axes[r_idx, 2].imshow(diff_vis)
            axes[r_idx, 2].set_title(
                f"3x Amplified |A-B|\ndHash={crow['dhash_hamming']}, pHash={crow['phash_hamming']}, SSIM={crow['gray128_ssim']:.4f}, MAD={crow['gray128_mad']:.2f}",
                fontsize=8.5,
            )
            for c_idx in range(3):
                axes[r_idx, c_idx].axis("off")
        fig.suptitle("Top Cross-Split (Train vs. Test) Perceptual Similarity Candidates by Category", fontsize=12)
        plt.tight_layout()
        p_nd = figures_dir / "pcb_near_duplicate_candidates.png"
        fig.savefig(p_nd, dpi=140, bbox_inches="tight")
        plt.close(fig)
        saved_files.append(p_nd.relative_to(project_root).as_posix())

    # 5. Quantitative distributions summary chart
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    cat_list = sorted(img_df["category"].unique())

    # Luminance distribution
    lum_data = [img_df[img_df["category"] == c]["lum_mean"].to_numpy() for c in cat_list]
    axes[0, 0].boxplot(lum_data, tick_labels=cat_list, showfliers=True)
    axes[0, 0].set_title("Mean Grayscale Luminance (0-255) by Category")
    axes[0, 0].set_ylabel("Mean Luminance")

    # Laplacian variance (focus/texture proxy)
    lap_data = [img_df[img_df["category"] == c]["laplacian_var"].to_numpy() for c in cat_list]
    axes[0, 1].boxplot(lap_data, tick_labels=cat_list, showfliers=True)
    axes[0, 1].set_title("Laplacian Variance (Focus / High-Freq Texture Proxy)")
    axes[0, 1].set_ylabel("Laplacian Variance")

    # Defect area fraction (%) on log10 scale
    area_data = [
        img_df[(img_df["category"] == c) & (img_df["image_label"] == "anomaly")]["fg_area_fraction"].to_numpy() * 100.0
        for c in cat_list
    ]
    axes[1, 0].boxplot(area_data, tick_labels=cat_list, showfliers=True)
    axes[1, 0].set_yscale("log")
    axes[1, 0].set_title("Anomalous Area Fraction (%) per Image (Log Scale)")
    axes[1, 0].set_ylabel("Defect Area (% of Image)")

    # Connected components per anomalous image
    cc_data = [
        img_df[(img_df["category"] == c) & (img_df["image_label"] == "anomaly")]["fg_connected_components"].to_numpy()
        for c in cat_list
    ]
    axes[1, 1].boxplot(cc_data, tick_labels=cat_list, showfliers=True)
    axes[1, 1].set_title("Connected Defect Components per Anomalous Image")
    axes[1, 1].set_ylabel("Connected Components")

    fig.suptitle("VisA PCB1-PCB4 — Image Quality & Defect Geometry Distributions", fontsize=13)
    plt.tight_layout()
    p_dist = figures_dir / "pcb_distributions_summary.png"
    fig.savefig(p_dist, dpi=140, bbox_inches="tight")
    plt.close(fig)
    saved_files.append(p_dist.relative_to(project_root).as_posix())

    return saved_files


def main() -> None:
    parser = argparse.ArgumentParser(description="Run reproducible EDA on VisA PCB1-PCB4.")
    parser.add_argument("--manifest", type=Path, default=Path("data/manifests/visa_pcb_manifest.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/experiment_runs/phase_1b_eda"))
    parser.add_argument("--figures-dir", type=Path, default=Path("docs/dataset/figures/phase_1b"))
    parser.add_argument("--categories", nargs="+", default=None, help="Optional subset e.g. pcb1 pcb2")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    project_root = resolve_project_root()

    out_dir = args.output_dir if args.output_dir.is_absolute() else project_root / args.output_dir
    fig_dir = args.figures_dir if args.figures_dir.is_absolute() else project_root / args.figures_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    LOGGER.info("Loading manifest from %s", args.manifest)
    manifest_df, skipped_manifest = load_and_validate_manifest(project_root, args.manifest, args.categories)
    LOGGER.info("Validated %d manifest rows (%d skipped)", len(manifest_df), len(skipped_manifest))

    img_df, comp_df, extra = analyze_images_and_masks(project_root, manifest_df)
    LOGGER.info("Analyzed %d images and %d defect components", len(img_df), len(comp_df))

    cat_stats_df, defect_stats_df = build_summary_tables(img_df, comp_df, extra["rgb_moments"])
    cand_df, nd_stats = find_near_duplicate_candidates(extra["perceptual_cache"])
    figure_paths = generate_contact_sheets(project_root, fig_dir, img_df, cand_df, args.seed)

    # Save concise machine-readable summary tables & JSON
    cat_stats_csv = out_dir / "category_statistics.csv"
    defect_stats_csv = out_dir / "defect_mask_statistics.csv"
    nd_csv = out_dir / "near_duplicate_candidates.csv"
    summary_json = out_dir / "eda_summary.json"

    cat_stats_df.to_csv(cat_stats_csv, index=False)
    defect_stats_df.to_csv(defect_stats_csv, index=False)
    cand_df.to_csv(nd_csv, index=False)

    # Edge cases & multi-class summary for JSON
    anom_df = img_df[img_df["image_label"] == "anomaly"]
    anomaly_overall_stats = {}
    for cat in sorted(anom_df["category"].unique()):
        sub = anom_df[anom_df["category"] == cat]
        anomaly_overall_stats[cat] = {
            "fg_area_pct_min": round(float(sub["fg_area_fraction"].min() * 100.0), 5),
            "fg_area_pct_median": round(float(sub["fg_area_fraction"].median() * 100.0), 5),
            "fg_area_pct_mean": round(float(sub["fg_area_fraction"].mean() * 100.0), 5),
            "fg_area_pct_max": round(float(sub["fg_area_fraction"].max() * 100.0), 5),
            "fg_pixels_min": int(sub["fg_pixels"].min()),
            "fg_pixels_median": int(sub["fg_pixels"].median()),
            "fg_pixels_max": int(sub["fg_pixels"].max()),
            "multi_class_image_count": int((sub["num_defect_classes"] > 1).sum()),
            "max_classes_in_single_image": int(sub["num_defect_classes"].max()),
            "multi_component_image_count": int((sub["fg_connected_components"] > 1).sum()),
            "max_components_in_single_image": int(sub["fg_connected_components"].max()),
            "bbox_w_median": int(sub["fg_bbox_width"].median()),
            "bbox_h_median": int(sub["fg_bbox_height"].median()),
            "bbox_w_max": int(sub["fg_bbox_width"].max()),
            "bbox_h_max": int(sub["fg_bbox_height"].max()),
        }

    notable_cases = {
        "smallest_5": anom_df.sort_values("fg_area_fraction", ascending=True)[
            ["category", "filename", "official_split", "annotation_label", "fg_pixels", "fg_area_fraction", "fg_bbox_width", "fg_bbox_height", "fg_connected_components"]
        ].head(5).to_dict(orient="records"),
        "largest_5": anom_df.sort_values("fg_area_fraction", ascending=False)[
            ["category", "filename", "official_split", "annotation_label", "fg_pixels", "fg_area_fraction", "fg_bbox_width", "fg_bbox_height", "fg_connected_components"]
        ].head(5).to_dict(orient="records"),
        "most_fragmented_5": anom_df.sort_values("fg_connected_components", ascending=False)[
            ["category", "filename", "official_split", "annotation_label", "fg_pixels", "fg_area_fraction", "fg_connected_components"]
        ].head(5).to_dict(orient="records"),
        "three_class_images": anom_df[anom_df["num_defect_classes"] >= 3][
            ["category", "filename", "official_split", "annotation_label", "defect_ids", "fg_pixels", "fg_area_fraction"]
        ].to_dict(orient="records"),
        "most_elongated_components_5": comp_df.assign(
            bbox_aspect=np.maximum(comp_df["bbox_width"] / comp_df["bbox_height"], comp_df["bbox_height"] / comp_df["bbox_width"])
        ).sort_values("bbox_aspect", ascending=False)[
            ["category", "filename", "defect_name", "component_area_pixels", "bbox_width", "bbox_height", "bbox_aspect"]
        ].head(5).to_dict(orient="records"),
    }

    summary_payload = {
        "seed": args.seed,
        "manifest": args.manifest.as_posix(),
        "categories_analyzed": sorted(img_df["category"].unique().tolist()),
        "total_images_analyzed": int(len(img_df)),
        "skipped_manifest_count": len(skipped_manifest),
        "skipped_runtime_count": len(extra["skipped_runtime"]),
        "skipped_records": skipped_manifest + extra["skipped_runtime"],
        "rgb_moments": extra["rgb_moments"],
        "anomaly_overall_stats": anomaly_overall_stats,
        "near_duplicate_stats": nd_stats,
        "notable_cases": notable_cases,
        "generated_figures": figure_paths,
        "output_files": [
            cat_stats_csv.relative_to(project_root).as_posix(),
            defect_stats_csv.relative_to(project_root).as_posix(),
            nd_csv.relative_to(project_root).as_posix(),
            summary_json.relative_to(project_root).as_posix(),
        ],
    }

    with open(summary_json, "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2)

    LOGGER.info("Saved EDA artifacts to %s and figures to %s", out_dir, fig_dir)


if __name__ == "__main__":
    main()
