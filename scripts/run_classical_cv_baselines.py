"""Run Phase 2A classical computer-vision anomaly-detection baselines.

Trains independent category-specific Isolation Forest and One-Class SVM models
strictly on normal train_core images, calibrates candidate quantile thresholds
on val_normal, and evaluates on dev_validation. Enforces an explicit guard
against loading or evaluating final_test.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import logging
import os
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
from circuitsentry.data.splits import (  # noqa: E402
    FinalTestAccessError,
    assert_partition_allowed,
    load_dev_partition_csv,
)
from circuitsentry.evaluation.metrics import (  # noqa: E402
    compute_operating_point_metrics,
    compute_ranking_metrics,
)
from circuitsentry.feature_extraction.classical import (  # noqa: E402
    ClassicalFeatureConfig,
    extract_features_for_image,
)
from circuitsentry.preprocessing.classical import (  # noqa: E402
    load_rgb_image,
    resize_aspect_preserving,
)

LOGGER = logging.getLogger("circuitsentry.run_classical_cv_baselines")


def get_process_peak_rss_mb() -> float | None:
    """Return current process peak working set in MB on Windows, if available."""
    if os.name != "nt":
        return None
    try:
        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_ulong),
                ("PageFaultCount", ctypes.c_ulong),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        pmc = PROCESS_MEMORY_COUNTERS()
        pmc.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
        handle = ctypes.windll.kernel32.GetCurrentProcess()
        if ctypes.windll.psapi.GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb):
            return round(pmc.PeakWorkingSetSize / (1024.0 * 1024.0), 2)
    except Exception:
        return None
    return None


def extract_matrix_for_split(
    project_root: Path,
    split_df: pd.DataFrame,
    max_side: int,
    feat_cfg: ClassicalFeatureConfig,
    pad_to_square: bool = False,
) -> tuple[np.ndarray, tuple[int, int]]:
    """Extract deterministic feature matrix for all rows in a category split DataFrame."""
    rows: list[np.ndarray] = []
    resized_hw: tuple[int, int] | None = None
    for _, row in split_df.iterrows():
        rgb = load_rgb_image(project_root / row["relative_image_path"])
        proc = resize_aspect_preserving(rgb, max_side=max_side, pad_to_square=pad_to_square)
        if resized_hw is None:
            resized_hw = (int(proc.shape[0]), int(proc.shape[1]))
        vec = extract_features_for_image(proc, feat_cfg)
        rows.append(vec)
    assert resized_hw is not None
    return np.vstack(rows), resized_hw


def build_feature_config(name: str, cfg_dict: dict[str, Any]) -> ClassicalFeatureConfig:
    """Construct ClassicalFeatureConfig from YAML dictionary."""
    return ClassicalFeatureConfig(
        name=name,
        include_hog=bool(cfg_dict["include_hog"]),
        hsv_bins=tuple(int(x) for x in cfg_dict["hsv_bins"]),
        lbp_radius_fine=int(cfg_dict["lbp_radius_fine"]),
        lbp_points_fine=int(cfg_dict["lbp_points_fine"]),
        lbp_radius_coarse=int(cfg_dict["lbp_radius_coarse"]),
        lbp_points_coarse=int(cfg_dict["lbp_points_coarse"]),
        lbp_grid=tuple(int(x) for x in cfg_dict["lbp_grid"]),
        hog_orientations=int(cfg_dict.get("hog_orientations", 9)),
        hog_pixels_per_cell=tuple(int(x) for x in cfg_dict.get("hog_pixels_per_cell", [32, 32])),
        hog_cells_per_block=tuple(int(x) for x in cfg_dict.get("hog_cells_per_block", [2, 2])),
    )


def build_model_config(
    algo_name: str,
    algo_dict: dict[str, Any],
    use_pca: bool,
    pca_variance_ratio: float,
    seed: int,
) -> ClassicalModelConfig:
    """Construct ClassicalModelConfig from YAML dictionary."""
    if algo_name == "isolation_forest":
        return ClassicalModelConfig(
            algorithm="isolation_forest",
            random_state=seed,
            use_pca=use_pca,
            pca_variance_ratio=pca_variance_ratio,
            if_n_estimators=int(algo_dict["n_estimators"]),
            if_max_samples=algo_dict["max_samples"],
            if_contamination=algo_dict["contamination"],
        )
    if algo_name == "one_class_svm":
        return ClassicalModelConfig(
            algorithm="one_class_svm",
            random_state=seed,
            use_pca=use_pca,
            pca_variance_ratio=pca_variance_ratio,
            ocsvm_kernel=str(algo_dict["kernel"]),
            ocsvm_nu=float(algo_dict["nu"]),
            ocsvm_gamma=algo_dict["gamma"],
        )
    raise ValueError(f"Unsupported algorithm in config: {algo_name}")


def feature_names_config_a(cfg: ClassicalFeatureConfig) -> list[str]:
    """Generate human-readable feature names for Configuration A (120 dims)."""
    names: list[str] = []
    for ch, n_b in zip(("H", "S", "V"), cfg.hsv_bins):
        names.extend([f"hsv_{ch}_{i}" for i in range(n_b)])
    names.extend([
        "gray_mean", "gray_std", "gray_min", "gray_max",
        "gray_p05", "gray_p25", "gray_p50", "gray_p75", "gray_p95",
        "gray_skew", "gray_kurt", "gray_lap_var", "gray_sobel_mean", "gray_sobel_std",
    ])
    n_grid = cfg.lbp_grid[0] * cfg.lbp_grid[1]
    for g in range(n_grid):
        names.extend([f"lbp_fine_g{g}_b{b}" for b in range(cfg.lbp_points_fine + 2)])
    names.extend([f"lbp_coarse_b{b}" for b in range(cfg.lbp_points_coarse + 2)])
    return names


def generate_diagnostic_figures(
    project_root: Path,
    figures_dir: Path,
    summary_df: pd.DataFrame,
    scores_df: pd.DataFrame,
    failures_df: pd.DataFrame,
) -> list[str]:
    """Create Phase 2A diagnostic charts and failure-case contact sheet."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []

    # 1. ROC AUC & Average Precision comparison across categories and configs
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    cats = sorted(summary_df["category"].unique())
    combos = (
        summary_df[["resolution_max_side", "feature_config", "algorithm"]]
        .drop_duplicates()
        .sort_values(["resolution_max_side", "feature_config", "algorithm"])
    )
    x = np.arange(len(cats))
    width = 0.095
    offsets = np.linspace(-(len(combos) - 1) / 2.0, (len(combos) - 1) / 2.0, len(combos)) * width

    for idx_c, (_, comb) in enumerate(combos.iterrows()):
        res = comb["resolution_max_side"]
        fcfg = comb["feature_config"]
        alg = comb["algorithm"]
        short_f = "A(CT)" if "config_a" in fcfg else "B(CT+HOG)"
        short_a = "IF" if alg == "isolation_forest" else "OCSVM"
        lbl = f"{res}px {short_f} {short_a}"
        sub = summary_df[
            (summary_df["resolution_max_side"] == res)
            & (summary_df["feature_config"] == fcfg)
            & (summary_df["algorithm"] == alg)
        ].set_index("category").loc[cats]
        axes[0].bar(x + offsets[idx_c], sub["roc_auc"].to_numpy(), width=width, label=lbl)
        axes[1].bar(x + offsets[idx_c], sub["average_precision"].to_numpy(), width=width, label=lbl)

    axes[0].axhline(0.5, color="black", linestyle="--", linewidth=0.9, label="Random (0.50)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(cats)
    axes[0].set_ylim(0.0, 1.05)
    axes[0].set_title("dev_validation Image-Level ROC AUC")
    axes[0].set_ylabel("ROC AUC")

    axes[1].axhline(0.5, color="black", linestyle="--", linewidth=0.9, label="Baseline (0.50)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(cats)
    axes[1].set_ylim(0.0, 1.05)
    axes[1].set_title("dev_validation Average Precision (AP)")
    axes[1].set_ylabel("Average Precision")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, fontsize=8)
    fig.suptitle("Phase 2A Classical CV Baselines — Per-Category Discrimination (dev_validation, 20+20/cat)", fontsize=12)
    plt.tight_layout(rect=[0, 0.14, 1, 0.94])
    p1 = figures_dir / "classical_roc_auc_comparison.png"
    fig.savefig(p1, dpi=140, bbox_inches="tight")
    plt.close(fig)
    saved.append(p1.relative_to(project_root).as_posix())

    # 2. Best overall macro-AUROC combo: score distributions & confusion matrices at p95
    macro = (
        summary_df.groupby(["resolution_max_side", "feature_config", "algorithm"], as_index=False)["roc_auc"]
        .mean()
        .sort_values("roc_auc", ascending=False)
    )
    best = macro.iloc[0]
    sub_best_sum = summary_df[
        (summary_df["resolution_max_side"] == best["resolution_max_side"])
        & (summary_df["feature_config"] == best["feature_config"])
        & (summary_df["algorithm"] == best["algorithm"])
    ].set_index("category").loc[cats]
    sub_best_sc = scores_df[
        (scores_df["resolution_max_side"] == best["resolution_max_side"])
        & (scores_df["feature_config"] == best["feature_config"])
        & (scores_df["algorithm"] == best["algorithm"])
    ]

    fig, axes = plt.subplots(2, len(cats), figsize=(15, 7))
    for i, cat in enumerate(cats):
        sc_cat = sub_best_sc[sub_best_sc["category"] == cat]
        s_norm = sc_cat[sc_cat["image_label"] == "normal"]["anomaly_score"].to_numpy()
        s_anom = sc_cat[sc_cat["image_label"] == "anomaly"]["anomaly_score"].to_numpy()
        thr_p95 = float(sub_best_sum.loc[cat, "p95_threshold"])
        axes[0, i].boxplot([s_norm, s_anom], tick_labels=["dev_norm", "dev_anom"])
        axes[0, i].axhline(thr_p95, color="red", linestyle="--", linewidth=1.1, label="val_p95")
        axes[0, i].set_title(f"{cat} (AUC={sub_best_sum.loc[cat, 'roc_auc']:.3f})")
        if i == 0:
            axes[0, i].set_ylabel("Anomaly Score (higher=anomalous)")
        axes[0, i].legend(fontsize=8)

        cm = np.array(
            [
                [int(sub_best_sum.loc[cat, "p95_tn"]), int(sub_best_sum.loc[cat, "p95_fp"])],
                [int(sub_best_sum.loc[cat, "p95_fn"]), int(sub_best_sum.loc[cat, "p95_tp"])],
            ]
        )
        axes[1, i].imshow(cm, cmap="Blues", vmin=0, vmax=20)
        for r in range(2):
            for c in range(2):
                axes[1, i].text(c, r, str(cm[r, c]), ha="center", va="center", fontsize=11, fontweight="bold")
        axes[1, i].set_xticks([0, 1])
        axes[1, i].set_xticklabels(["Pred N", "Pred A"])
        axes[1, i].set_yticks([0, 1])
        axes[1, i].set_yticklabels(["True N", "True A"])
        axes[1, i].set_title(f"p95 CM (R={sub_best_sum.loc[cat, 'p95_recall']:.2f}, FPR={sub_best_sum.loc[cat, 'p95_fpr']:.2f})")

    fig.suptitle(
        f"Best Macro-AUROC Classical Config: {best['resolution_max_side']}px | {best['feature_config']} | {best['algorithm']}",
        fontsize=11.5,
    )
    plt.tight_layout()
    p2 = figures_dir / "classical_score_distributions_and_cm.png"
    fig.savefig(p2, dpi=140, bbox_inches="tight")
    plt.close(fig)
    saved.append(p2.relative_to(project_root).as_posix())

    # 3. Failure-case visual diagnostic (up to 4 false negatives and 4 false positives from best combo)
    best_fail = failures_df[
        (failures_df["resolution_max_side"] == best["resolution_max_side"])
        & (failures_df["feature_config"] == best["feature_config"])
        & (failures_df["algorithm"] == best["algorithm"])
    ]
    fns = best_fail[best_fail["error_type"] == "FN"].head(4)
    fps = best_fail[best_fail["error_type"] == "FP"].head(2)
    picked = pd.concat([fns, fps], ignore_index=True)
    if not picked.empty:
        fig, axes = plt.subplots(len(picked), 2, figsize=(10.5, 2.9 * len(picked)))
        if len(picked) == 1:
            axes = np.expand_dims(axes, axis=0)
        for r_idx, (_, frow) in enumerate(picked.iterrows()):
            with Image.open(project_root / frow["relative_image_path"]) as im:
                rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
            th, tw = int(rgb.shape[0] * 420 / rgb.shape[1]), 420
            rgb_s = cv2.resize(rgb, (tw, th), interpolation=cv2.INTER_AREA)
            axes[r_idx, 0].imshow(rgb_s)
            axes[r_idx, 0].set_title(
                f"{frow['error_type']} | {frow['category']} | {frow['filename']} ({frow['defect_labels']})\n"
                f"score={frow['anomaly_score']:.4f} vs p95={frow['p95_threshold']:.4f}",
                fontsize=8,
            )
            axes[r_idx, 0].axis("off")

            if frow["relative_mask_path"]:
                with Image.open(project_root / frow["relative_mask_path"]) as mim:
                    m = np.asarray(mim)
                m_s = cv2.resize(m, (tw, th), interpolation=cv2.INTER_NEAREST)
                ov = rgb_s.copy()
                ov[m_s > 0] = [255, 60, 60]
                axes[r_idx, 1].imshow(ov)
                axes[r_idx, 1].set_title("Ground-Truth Mask Overlay (Red)", fontsize=8)
            else:
                axes[r_idx, 1].imshow(rgb_s)
                axes[r_idx, 1].set_title("Normal Sample (No Defect Mask)", fontsize=8)
            axes[r_idx, 1].axis("off")

        fig.suptitle(f"Representative Failure Cases at val_p95 ({best['feature_config']} | {best['algorithm']})", fontsize=11)
        plt.tight_layout()
        p3 = figures_dir / "classical_failure_examples.png"
        fig.savefig(p3, dpi=140, bbox_inches="tight")
        plt.close(fig)
        saved.append(p3.relative_to(project_root).as_posix())

    return saved


def run_experiment(config_path: Path, categories_override: list[str] | None = None) -> dict[str, Any]:
    """Execute Phase 2A baseline sweep and persist results."""
    t_start = time.perf_counter()
    tracemalloc.start()

    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    seed = int(cfg["random_seed"])
    split_cfg = cfg["splits"]
    split_dir_rel = Path(split_cfg["split_dir"])

    for key in ("train_partition", "val_partition", "eval_partition"):
        assert_partition_allowed(str(split_cfg[key]))

    categories = categories_override or list(split_cfg["categories"])
    train_df = load_dev_partition_csv(PROJECT_ROOT, split_dir_rel, split_cfg["train_partition"], categories)
    val_df = load_dev_partition_csv(PROJECT_ROOT, split_dir_rel, split_cfg["val_partition"], categories)
    dev_df = load_dev_partition_csv(PROJECT_ROOT, split_dir_rel, split_cfg["eval_partition"], categories)

    out_dir = PROJECT_ROOT / cfg["outputs"]["artifacts_dir"]
    fig_dir = PROJECT_ROOT / cfg["outputs"]["figures_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    pad_to_square = bool(cfg["preprocessing"].get("pad_to_square", False))
    resolutions = [int(r) for r in cfg["preprocessing"]["resolutions_max_side"]]
    quantiles = [float(q) for q in cfg["calibration"]["quantiles"]]

    summary_rows: list[dict[str, Any]] = []
    pca_records: list[dict[str, Any]] = []
    dev_score_rows: list[dict[str, Any]] = []
    failure_rows: list[dict[str, Any]] = []
    feature_diag_rows: list[dict[str, Any]] = []

    for max_side in resolutions:
        for feat_name, feat_dict in cfg["feature_configs"].items():
            feat_cfg = build_feature_config(feat_name, feat_dict)
            use_pca = bool(feat_dict.get("use_pca", False))
            pca_var = float(feat_dict.get("pca_variance_ratio", 0.95))

            for cat in categories:
                tr_cat = train_df[train_df["category"] == cat].reset_index(drop=True)
                va_cat = val_df[val_df["category"] == cat].reset_index(drop=True)
                dv_cat = dev_df[dev_df["category"] == cat].reset_index(drop=True)

                t_feat0 = time.perf_counter()
                x_train, resized_hw = extract_matrix_for_split(PROJECT_ROOT, tr_cat, max_side, feat_cfg, pad_to_square)
                x_val, _ = extract_matrix_for_split(PROJECT_ROOT, va_cat, max_side, feat_cfg, pad_to_square)
                x_dev, _ = extract_matrix_for_split(PROJECT_ROOT, dv_cat, max_side, feat_cfg, pad_to_square)
                feat_elapsed = round(time.perf_counter() - t_feat0, 3)

                y_dev = (dv_cat["image_label"] == "anomaly").astype(int).to_numpy()

                # Diagnostic univariate feature separation on Config A (top Cohen's d on dev_validation)
                if not feat_cfg.include_hog and max_side == resolutions[0]:
                    fnames = feature_names_config_a(feat_cfg)
                    x_dev_n = x_dev[y_dev == 0]
                    x_dev_a = x_dev[y_dev == 1]
                    pooled_std = np.sqrt(0.5 * (x_dev_n.var(axis=0) + x_dev_a.var(axis=0)))
                    cohen_d = np.where(pooled_std > 1e-12, (x_dev_a.mean(axis=0) - x_dev_n.mean(axis=0)) / pooled_std, 0.0)
                    top_idx = np.argsort(np.abs(cohen_d))[::-1][:5]
                    for rank_f, f_idx in enumerate(top_idx, start=1):
                        feature_diag_rows.append(
                            {
                                "category": cat,
                                "resolution_max_side": max_side,
                                "rank": rank_f,
                                "feature_name": fnames[f_idx],
                                "cohens_d_anom_minus_norm": round(float(cohen_d[f_idx]), 4),
                            }
                        )

                for algo_name, algo_dict in cfg["algorithms"].items():
                    model_cfg = build_model_config(algo_name, algo_dict, use_pca, pca_var, seed)
                    pipeline = ClassicalAnomalyPipeline(model_cfg)

                    t_fit0 = time.perf_counter()
                    pipeline.fit(x_train)
                    fit_elapsed = round(time.perf_counter() - t_fit0, 4)

                    val_scores = pipeline.score_samples(x_val)
                    dev_scores = pipeline.score_samples(x_dev)
                    thresholds = calibrate_normal_quantile_thresholds(val_scores, quantiles)
                    ranking = compute_ranking_metrics(y_dev, dev_scores)
                    pca_meta = pipeline.pca_metadata(x_train.shape[1])

                    pca_records.append(
                        {
                            "category": cat,
                            "resolution_max_side": max_side,
                            "resized_hw": f"{resized_hw[0]}x{resized_hw[1]}",
                            "feature_config": feat_name,
                            "algorithm": algo_name,
                            **pca_meta,
                        }
                    )

                    row_summary: dict[str, Any] = {
                        "category": cat,
                        "resolution_max_side": max_side,
                        "resized_hw": f"{resized_hw[0]}x{resized_hw[1]}",
                        "feature_config": feat_name,
                        "algorithm": algo_name,
                        "raw_feature_dim": int(x_train.shape[1]),
                        "retained_dim": int(pca_meta["retained_dim"]),
                        "pca_explained_var": float(pca_meta["explained_variance_ratio_sum"]),
                        "n_train_core": int(len(tr_cat)),
                        "n_val_normal": int(len(va_cat)),
                        "n_dev_normal": int((y_dev == 0).sum()),
                        "n_dev_anomaly": int((y_dev == 1).sum()),
                        "val_score_mean": round(float(val_scores.mean()), 5),
                        "val_score_std": round(float(val_scores.std()), 5),
                        "dev_norm_score_mean": round(float(dev_scores[y_dev == 0].mean()), 5),
                        "dev_anom_score_mean": round(float(dev_scores[y_dev == 1].mean()), 5),
                        "roc_auc": round(ranking["roc_auc"], 5),
                        "average_precision": round(ranking["average_precision"], 5),
                        "feat_extract_sec": feat_elapsed,
                        "fit_sec": fit_elapsed,
                    }

                    for q_label, thr in thresholds.items():
                        op = compute_operating_point_metrics(y_dev, dev_scores, thr)
                        row_summary[f"{q_label}_threshold"] = round(op["threshold"], 5)
                        row_summary[f"{q_label}_precision"] = round(op["precision"], 5)
                        row_summary[f"{q_label}_recall"] = round(op["recall"], 5)
                        row_summary[f"{q_label}_f1"] = round(op["f1"], 5)
                        row_summary[f"{q_label}_fpr"] = round(op["fpr"], 5)
                        row_summary[f"{q_label}_fnr"] = round(op["fnr"], 5)
                        row_summary[f"{q_label}_tn"] = op["tn"]
                        row_summary[f"{q_label}_fp"] = op["fp"]
                        row_summary[f"{q_label}_fn"] = op["fn"]
                        row_summary[f"{q_label}_tp"] = op["tp"]

                    summary_rows.append(row_summary)

                    thr_p95 = thresholds["p95"]
                    for idx_d, (_, drow) in enumerate(dv_cat.iterrows()):
                        sc_val = float(dev_scores[idx_d])
                        y_true_i = int(y_dev[idx_d])
                        y_pred_i = int(sc_val >= thr_p95)
                        dev_score_rows.append(
                            {
                                "category": cat,
                                "resolution_max_side": max_side,
                                "feature_config": feat_name,
                                "algorithm": algo_name,
                                "filename": drow["filename"],
                                "relative_image_path": drow["relative_image_path"],
                                "image_label": drow["image_label"],
                                "defect_labels": drow["defect_labels"],
                                "anomaly_score": round(sc_val, 6),
                                "p95_threshold": round(thr_p95, 6),
                                "pred_at_p95": y_pred_i,
                            }
                        )
                        if y_pred_i != y_true_i:
                            failure_rows.append(
                                {
                                    "category": cat,
                                    "resolution_max_side": max_side,
                                    "feature_config": feat_name,
                                    "algorithm": algo_name,
                                    "error_type": "FN" if y_true_i == 1 else "FP",
                                    "filename": drow["filename"],
                                    "relative_image_path": drow["relative_image_path"],
                                    "relative_mask_path": drow["relative_mask_path"],
                                    "defect_labels": drow["defect_labels"],
                                    "anomaly_score": round(sc_val, 6),
                                    "p95_threshold": round(thr_p95, 6),
                                }
                            )

                    LOGGER.info(
                        "[%s | %dpx | %s | %s] AUC=%.4f AP=%.4f | p95 R=%.2f FPR=%.2f F1=%.2f",
                        cat,
                        max_side,
                        feat_name,
                        algo_name,
                        ranking["roc_auc"],
                        ranking["average_precision"],
                        row_summary["p95_recall"],
                        row_summary["p95_fpr"],
                        row_summary["p95_f1"],
                    )

    summary_df = pd.DataFrame(summary_rows)
    scores_df = pd.DataFrame(dev_score_rows)
    failures_df = pd.DataFrame(failure_rows)
    feat_diag_df = pd.DataFrame(feature_diag_rows)

    # Macro averages across categories per (resolution, feature_config, algorithm)
    macro_cols = [
        "roc_auc", "average_precision",
        "p95_precision", "p95_recall", "p95_f1", "p95_fpr", "p95_fnr",
        "p97.5_precision", "p97.5_recall", "p97.5_f1", "p97.5_fpr",
        "p99_precision", "p99_recall", "p99_f1", "p99_fpr",
    ]
    macro_df = (
        summary_df.groupby(["resolution_max_side", "feature_config", "algorithm"], as_index=False)[macro_cols]
        .mean()
        .round(5)
    )

    fig_paths = generate_diagnostic_figures(PROJECT_ROOT, fig_dir, summary_df, scores_df, failures_df)

    _, peak_tracemalloc = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    total_sec = round(time.perf_counter() - t_start, 2)
    peak_rss_mb = get_process_peak_rss_mb()

    summary_df.to_csv(out_dir / "results_summary.csv", index=False)
    macro_df.to_csv(out_dir / "macro_averages.csv", index=False)
    scores_df.to_csv(out_dir / "per_image_dev_scores.csv", index=False)
    failures_df.to_csv(out_dir / "failure_cases.csv", index=False)
    feat_diag_df.to_csv(out_dir / "feature_diagnostics_top_cohens_d.csv", index=False)

    with open(out_dir / "pca_metadata.json", "w", encoding="utf-8") as f:
        json.dump(pca_records, f, indent=2)

    run_meta = {
        "experiment_name": cfg["experiment_name"],
        "seed": seed,
        "categories": categories,
        "resolutions_max_side": resolutions,
        "final_test_accessed": False,
        "total_runtime_sec": total_sec,
        "peak_tracemalloc_mb": round(peak_tracemalloc / (1024.0 * 1024.0), 2),
        "process_peak_rss_mb": peak_rss_mb,
        "generated_figures": fig_paths,
        "macro_averages": macro_df.to_dict(orient="records"),
    }
    with open(out_dir / "run_metadata.json", "w", encoding="utf-8") as f:
        json.dump(run_meta, f, indent=2)

    with open(out_dir / "results_summary.json", "w", encoding="utf-8") as f:
        json.dump({"macro_averages": macro_df.to_dict(orient="records"), "per_category": summary_rows}, f, indent=2)

    LOGGER.info("Phase 2A complete in %.2fs (peak RSS=%s MB)", total_sec, peak_rss_mb)
    return run_meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 2A classical CV baselines on VisA PCB1-PCB4.")
    parser.add_argument("--config", type=Path, default=Path("configs/experiments/phase_2a_classical.yaml"))
    parser.add_argument("--categories", nargs="+", default=None, help="Optional subset e.g. pcb1 pcb2")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    cfg_path = args.config if args.config.is_absolute() else PROJECT_ROOT / args.config
    meta = run_experiment(cfg_path, categories_override=args.categories)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
