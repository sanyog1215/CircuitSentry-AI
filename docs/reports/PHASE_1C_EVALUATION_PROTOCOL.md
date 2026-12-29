# Phase 1C — Leakage-Aware Evaluation Protocol & Development Split Report

**Project:** CircuitSentry AI  
**Date:** 2026-12-27  
**Random Seed:** `42`  
**Final Readiness Classification:** **READY (Evaluation Protocol & Derived Splits Verified — Ready for Phase 2 Approval)**

---

## 1. Evaluation Design Overview

To enable rigorous, leakage-free development while keeping the official VisA `1cls` split untouched, Phase 1C establishes four logical partitions plus an explicit near-duplicate exclusion manifest under `data/splits/derived/phase_1c/`:

- **`train_core` (`3,071`):** ~85% of official normal `train` images (grouped by sequential near-duplicates; retains `pcb1/0188.JPG`).
- **`val_normal` (`543`):** ~15% of official normal `train` images (grouped by sequential near-duplicates; zero anomalies) for normal-score stability and quantile threshold calibration.
- **`dev_validation` (`160`):** `20` normal + `20` iterative-stratified anomalous images per category carved from the clean official `test` pool for model, backbone, and preprocessing comparison.
- **`final_test` (`641`):** Remaining `79–81` clean normal + `80` stratified anomalous images per category, strictly locked against tuning, selection, or threshold calibration.
- **`excluded_near_duplicates` (`1`):** `pcb1/Data/Images/Normal/0187.JPG`, excluded from clean `final_test` due to verified cross-split proximity to `train/Normal/0188.JPG`, preserved on disk and in `pcb_1cls.csv`.

---

## 2. Partition Counts by Category & Normal/Anomalous Breakdown

| Category | `train_core` (Normal) | `val_normal` (Normal) | `dev_validation` (Normal / Anomaly) | `final_test` (Normal / Anomaly) | `excluded_near_duplicates` | Total |
|---|---:|---:|---:|---:|---:|---:|
| `pcb1` | 768 | 136 | 20 / 20 (`40`) | 79 / 80 (`159`) | 1 (`0187.JPG`) | **1,104** |
| `pcb2` | 766 | 135 | 20 / 20 (`40`) | 80 / 80 (`160`) | 0 | **1,101** |
| `pcb3` | 769 | 136 | 20 / 20 (`40`) | 81 / 80 (`161`) | 0 | **1,106** |
| `pcb4` | 768 | 136 | 20 / 20 (`40`) | 81 / 80 (`161`) | 0 | **1,105** |
| **Total** | **3,071** | **543** | **80 / 80 (`160`)** | **321 / 320 (`641`)** | **1** | **4,416** |

---

## 3. Defect-Class Representation (`dev_validation` vs. `final_test`)

Iterative multi-label stratification (`seed = 42`) ensured **100% defect-class coverage** in both `dev_validation` and `final_test` (zero omitted rare classes):

| Category | Defect Class | Total Anomalous Occurrences | `dev_validation` (`20` imgs) | `final_test` (`80` imgs) |
|---|---|---:|---:|---:|
| `pcb1` | `bent` | 15 | 3 | 12 |
| `pcb1` | `melt` | 54 | 13 | 41 |
| `pcb1` | `missing` | 20 | 4 | 16 |
| `pcb1` | `scratch` | 21 | 4 | 17 |
| `pcb1` | *Multi-label images* | *9* | *3* | *6* |
| `pcb2` | `bent` | 15 | 3 | 12 |
| `pcb2` | `melt` | 55 | 10 | 45 |
| `pcb2` | `missing` | 19 | 4 | 15 |
| `pcb2` | `scratch` | 20 | 4 | 16 |
| `pcb2` | *Multi-label images* | *9* | *1* | *8* |
| `pcb3` | `bent` | 20 | 4 | 16 |
| `pcb3` | `melt` | 43 | 11 | 32 |
| `pcb3` | `missing` | 20 | 4 | 16 |
| `pcb3` | `scratch` | 25 | 5 | 20 |
| `pcb3` | *Multi-label images* | *7* | *3* | *4* |
| `pcb4` | `burnt` | 8 | 2 | 6 |
| `pcb4` | `damage` | 21 | 4 | 17 |
| `pcb4` | `dirt` | 42 | 8 | 34 |
| `pcb4` | `extra` | 30 | 6 | 24 |
| `pcb4` | `missing` | 33 | 6 | 27 |
| `pcb4` | `scratch` | 17 | 3 | 14 |
| `pcb4` | `wrong place` | 13 | 3 | 10 |
| `pcb4` | *Multi-label images* | *56* | *11* | *45* |

---

## 4. Full-Resolution Near-Duplicate Evidence & Leakage Mitigation

Exhaustive `64×64` ZNCC cross-split/within-split screening plus consecutive `N` vs. `N+1` full-resolution scans (`PSNR >= 24.5 dB`) across all `4,416` images verified every candidate at native resolution (`docs/dataset/figures/phase_1c/near_duplicate_verification.png`):

| Group ID | Scope | Members | Full-Res RGB SSIM | Full-Res PSNR (dB) | Full-Res MAD | Mitigation Applied |
|---|---|---|---:|---:|---:|---|
| **`ND-PCB1-CROSS-01`** | Cross-split (`train` vs `test`) | `pcb1/0188.JPG` (`train`), `pcb1/0187.JPG` (`test`) | `0.8565` | `29.47` | `6.61` | `0188.JPG` retained in `train_core`; `0187.JPG` excluded from clean `final_test` & logged in `excluded_near_duplicates.csv` |
| **`ND-PCB1-TRAIN-01`** | Within-train | `pcb1/0042.JPG`, `pcb1/0043.JPG` | `0.7747` | `27.37` | `7.82` | Grouped together so both remain in the same partition (`train_core` or `val_normal`) |
| **`ND-PCB2-TRAIN-01`** | Within-train *(new)* | `pcb2/0442.JPG`, `pcb2/0443.JPG` | `0.7251` | `27.05` | `7.76` | Grouped together so both remain in the same partition |
| **`ND-PCB4-TRAIN-01`** | Within-train *(expanded)* | `pcb4/0765.JPG`, `0766.JPG`, `0767.JPG` | `0.7881–0.8209` | `28.07–29.75` | `6.07–7.82` | All 3 grouped together in the same partition |

- **Contrast Against Naturally Similar Boards:** Non-duplicate high-ZNCC pairs (e.g., `pcb3/0215.JPG` vs. `0267.JPG` at `PSNR = 21.76 dB`, `pcb4/0351.JPG` vs. `0730.JPG` at `PSNR = 21.98 dB`, `SSIM = 0.4673`) clearly show shifted board/component edges in full-resolution difference images and were confirmed as distinct board captures.
- **Additional Missed Cross-Split Pairs:** **0** additional cross-split near-duplicates were found across `pcb1`–`pcb4`.

---

## 5. Threshold Policy & Final-Test Protection Rules

- **Threshold Calibration:** Candidate operating thresholds are derived **only from `val_normal`** normal-score quantiles (e.g., `p90`, `p95`, `p99`, `p99.5`). Scores are treated as relative anomaly scores, not calibrated probabilities. No single production threshold is chosen yet.
- **Metric Separation:** Report threshold-free discrimination (**Image AUROC/AP**, **Pixel AUROC/AP**, **AUPRO**) separately from operating-point metrics (**FPR**, **Recall**, **Precision**, **F1**, per-category confusion matrices).
- **Final-Test Protection:** `final_test.csv` is strictly read-only and locked until pre-registered candidate configurations are frozen after `dev_validation` experimentation.

---

## 6. Reproducibility & Automated Test Results

- **Generator Script:** `scripts/build_visa_evaluation_splits.py --seed 42`
- **Immutable Source Checksums:**
  - `data/splits/source/1cls.csv`: `a48557e6033318cb90556f706196bc9d247a776a23ea51aecee5a80dd0332995`
  - `data/splits/pcb_1cls.csv`: `8e5bc230f7108577d57a7c4aa8ab34e6684232a3c5a05eaf3e4739fb6dca6016`
- **Integration Test Suite (`tests/integration/test_visa_splits.py`):**
  - Command: `.venv\Scripts\python.exe -B -m pytest tests/integration/test_visa_splits.py -v`
  - Result: **`7 passed in 0.48s`** (verifying official split SHA-256 immutability, path existence & relativity, mask pairing, strict partition disjointness, near-duplicate group integrity, normal-only training/val partitions, full category & defect-class coverage, and `pcb1/0187.JPG` exclusion + official preservation).

---

## 7. Known Limitations & Final Readiness Classification

- **Custom Holdout Comparability:** Because `160` images are allocated to `dev_validation` and `1` near-duplicate is excluded, `final_test` (`641` images) is not directly comparable to published benchmarks on the full `802`-image VisA `1cls` test set.
- **Small Subtype Counts in `dev_validation`:** Rare classes (`pcb4` `burnt`: `2` dev images) carry higher variance during development ablations.
- **Readiness Classification:** **READY** — Leakage-aware development and final evaluation splits are generated, tested, and documented. Awaiting architecture review and explicit approval before **Phase 2**.
