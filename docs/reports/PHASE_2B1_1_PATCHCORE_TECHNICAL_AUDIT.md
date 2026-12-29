# Phase 2B1.1 — PatchCore Implementation Audit, Localization Diagnostics & Reproducibility Review

**Project:** CircuitSentry AI  
**Date:** 2026-12-27  
**Scope:** Technical audit of the **`pcb2`** Phase 2B1 PatchCore proof-of-concept (`configs/experiments/phase_2b1_patchcore_pcb2.yaml`, `scripts/run_patchcore_pilot.py`, `src/circuitsentry/*/patchcore.py`, `src/circuitsentry/evaluation/metrics.py`).  
**Compliance:** **`pcb2` only** (`train_core`: 766, `val_normal`: 135, `dev_validation`: 20 normal + 20 anomalous). `pcb1`, `pcb3`, `pcb4` were not run; `final_test` was never accessed; no new packages installed; raw images, masks, and split SHA-256 checksums untouched.

---

## 1. Executive Summary

- **Technical Soundness & Reproducibility:** The Phase 2B1 PatchCore implementation in `src/circuitsentry/` and `scripts/run_patchcore_pilot.py` is bug-free, deterministic (`seed = 42`), leak-free (`final_test` strictly blocked, thresholds calibrated on `val_normal` only), and **ready for controlled 4-category expansion (Phase 2B2)** once minor runtime/reporting upgrades are added.
- **Canonical Compliance:** Core patch-level k-center memory bank construction and Euclidean NN matching follow Roth et al. (CVPR 2022), with **five documented pilot simplifications**: frozen `ResNet18` instead of `WideResNet-50-2`, aspect-preserving mod-16 padding instead of square center-cropping, coreset construction in full `384`-D space without Johnson–Lindenstrauss (`JL`) sparse random projection, exact chunked PyTorch `torch.cdist` instead of FAISS, and raw max patch distance without neighborhood density reweighting.
- **Localization Root Cause (`Pixel AUROC 0.9752` / `AUPRO 0.877` vs. `Pixel AP 0.0851` / `Dice 0.0715` / `IoU 0.0371`):** Diagnostic sweeps (`sigma = 0.0` to `4.0`, bilinear/bicubic/nearest) prove that Gaussian smoothing is **not** the primary cause (`sigma = 0.0` gives `Pixel AP = 0.0867` vs. `0.0851`). Instead, low pixel precision/AP is jointly caused by: (a) **extreme foreground sparsity** (`0.1616%` positive pixels across the 40 images: `97,127 / 60,091,200`), (b) **`val_normal p99.5` background spillover around anomalous halos** (`0.42%` FPR on the 20 normal images = `126,643` FPs, vs. **`7.23%` FPR on anomalous-image background = `2,165,034` FPs**, yielding `25.9×` more FP pixels than TP pixels despite `91.23%` foreground pixel recall), and (c) coarse `38×48` feature stride (`~29.2` original pixels/step, `3×3` `AvgPool2d` receptive footprint `~88×88` original pixels).
- **1% vs. 5% Coreset Behavior:** Exact per-image audit proves the `0.9900` (`1%`) vs. `0.9750` (`5%`) image AUROC difference comes from **a single subtle anomaly (`056.JPG`, missing small SMD resistor)** dropping from rank 24 to rank 30 when denser `5%` coreset coverage pulls its distance down (`1.594 → 1.426`, `-0.1685`), while `5%` simultaneously eliminates both `p95` normal FPs (`0621.JPG`, `0400.JPG`, `FPR 0.10 → 0.00`) and raises `Pixel AUROC` (`0.9752 → 0.9773`) and `AUPRO@0.30` (`0.8748 → 0.8852`). Both image AUROCs fall well within overlapping 95% bootstrap CIs (`[0.960, 1.000]` vs. `[0.910, 1.000]`).

---

## 2. Canonical PatchCore Implementation Comparison

Compared against *Towards Total Recall in Industrial Anomaly Detection* (Roth et al., CVPR 2022):

| Canonical Component | Phase 2B1 Implementation | Classification | Impact Assessment |
|---|---|---|---|
| **1. Locally aware patch features** | `AvgPool2d(kernel_size=3, stride=1, padding=1)` applied to `layer2` and `layer3` (`ResNet18FeatureExtractor`) | **Implemented faithfully** | Preserves local neighborhood aggregation before concatenation (`384`-D). |
| **2. Multi-layer feature aggregation** | `layer3` (`256`-ch) bilinearly interpolated (`align_corners=False`) to `layer2` (`128`-ch) `(H2, W2)` and channel-concatenated; frozen ImageNet `ResNet18` instead of `WideResNet-50-2` | **Implemented with simplifications** | Exact spatial alignment mechanics; lighter `ResNet18` (`384`-D vs. `1536`-D) saves VRAM/runtime for pilot at potential cost of fine semantic capacity. |
| **3. Memory-bank construction** | Built strictly from normal `train_core` (`766` images) patch embeddings with no label leakage | **Implemented faithfully** | Clean split isolation; verified zero anomalous or `val_normal`/`final_test` leakage. |
| **4. Greedy coreset subsampling** | Greedy k-center (`greedy_kcenter_coreset`) in **full `384`-D `float32`** without Johnson–Lindenstrauss (`SparseRandomProjection`) | **Implemented with simplifications** | Exact k-center distances (`0/100` index mismatch vs. `cdist`), but missing JL projection caused `384px 5%` sequential loop to take **`893.8s`** vs. `<100s` projected. |
| **5. Nearest-neighbour scoring** | Exact chunked PyTorch `torch.cdist(..., p=2.0)` (`chunk_size=4096`, `float32`) instead of FAISS | **Implemented with simplifications** | Exact L2 distances (`atol=1e-6` verified vs. brute-force reference); fast enough at PCB2 scale (`0.23–0.89s` for 40 images). |
| **6. Image-level density reweighting** | Raw maximum patch distance $s^* = \max_p d_p$ used directly; canonical neighbor density factor $w = 1 - \frac{\exp(s^*)}{\sum_{m \in \mathcal{N}_b(m^*)} \exp(\|m^{\text{test},*} - m\|_2)}$ omitted | **Not implemented** | Diagnostic test (`b=9`, `384px 1%`) yielded identical ranking (`ImgAUC=0.9900`, `ImgAP=0.9917`), `p95 Rec=0.95 / FPR=0.10`, slight `p99 Rec` shift (`0.95 → 0.90`). Worth testing across all 4 categories in Phase 2B2. |
| **7. Anomaly-map interpolation & smoothing** | `F.interpolate(..., mode="bilinear", align_corners=False)` to `padded_hw`, followed by `cv2.GaussianBlur(sigma=4.0)` **before** cropping bottom zero-padding, then `cv2.resize(..., INTER_LINEAR)` to `(1070, 1404)` | **Implemented with simplifications** | Pre-crop vs. post-crop blur produces negligible delta on `pcb2` (`Pixel AP: 0.08510 vs. 0.08510`, `AUPRO: 0.87702 vs. 0.87710`), because bottom padding rows actually have *lower* patch distance (`1.092` vs. `1.228` active); still recommended to crop before blurring cleanly in Phase 2B2. |
| **8. Pixel-level localization metrics** | Pixel AUROC, Pixel AP, Dice, and IoU evaluated against exact `(1070, 1404)` binary masks (`raw > 0`) on all 40 `dev_validation` images; **AUPRO missing** from Phase 2B1 runner | **Implemented with simplifications** | Core pixel ranking & mask alignment verified; **AUPRO (`0.877–0.885` at `FPR ≤ 0.30`)** computed in this audit and recommended as mandatory in Phase 2B2. |

---

## 3. Code, Configuration & Data-Guard Verification

Reviewed files: `configs/experiments/phase_2b1_patchcore_pcb2.yaml`, `scripts/run_patchcore_pilot.py`, `src/circuitsentry/preprocessing/patchcore.py`, `src/circuitsentry/feature_extraction/patchcore.py`, `src/circuitsentry/anomaly_detection/patchcore.py`, `src/circuitsentry/evaluation/metrics.py`, `src/circuitsentry/data/splits.py`, `tests/unit/test_patchcore_components.py`, `tests/integration/test_patchcore_pipeline.py`, and all Phase 2B1 artifacts.

Verified invariants:
- **Backbone freezing:** `ResNet18FeatureExtractor` loads `ResNet18_Weights.IMAGENET1K_V1`, sets `requires_grad_(False)` (`0` trainable parameters), `.eval()`, and `@torch.no_grad()`.
- **Exact squared-norm check in `greedy_kcenter_coreset`:** Verified `x_norm2 + c_norm2 - 2*(x @ center)` clamped `>= 0` in `float32` against explicit `torch.cdist` on the first `2,000` real PCB2 `384px` `train_core` vectors (`5%`, `100` centers): **exact match (`0 / 100` differing indices)**.
- **Data access & calibration isolation:** `assert_partition_allowed` and `load_dev_partition_csv` strictly reject `final_test` and `excluded_near_duplicates`, and `validate_no_final_test_rows` enforces `image_label == "normal"` for `train_core` and `val_normal`.
- **Minor serialization/calibration observations (non-defects):**
  1. `scripts/run_patchcore_pilot.py` calibrated `pix_thresholds` on `val_maps_res` (`293×384` before `1070×1404` linear resize), whereas `dev_maps_orig` was evaluated at `(1070, 1404)`. Diagnostic check shows almost zero numerical difference (`val_p99.5`: `1.43263` vs. `1.43254`; `p99.5 Dice`: `0.07153` vs. `0.07150`).
  2. Saved `.npz` archive `filenames` (`pandas.Series.to_numpy()`) stored an `object` array requiring `allow_pickle=True` on read; switching to `.astype(str)` in Phase 2B2 avoids pickle dependency cleanly.

---

## 4. Memory-Bank & Coreset Audit (`pcb2`: 1% vs. 5%)

Verified `pcb2` memory-bank metadata and per-image `dev_validation` predictions (`384px`, `1,824` patches/img × `766` `train_core` images = `1,397,184` raw vectors in `384`-D `float32`):
- **1% coreset (`13,972` vectors, `20.467 MB`):** `Image AUROC = 0.9900`, `Image AP = 0.9917`, `p95 FPR = 0.10` (`2` FPs: `0621.JPG = 1.6884`, `0400.JPG = 1.6673` vs. `val_p95 = 1.6513`), `p99 FPR = 0.00 / Rec = 0.95`.
- **5% coreset (`69,859` vectors, `102.333 MB`):** `Image AUROC = 0.9750`, `Image AP = 0.9833`, `p95 FPR = 0.00` (`0` FPs; `0621.JPG → 1.5218`, `0400.JPG → 1.5348` vs. `val_p95 = 1.5891`), `Pixel AUROC = 0.9773`, `AUPRO@0.30 = 0.8852` (up from `0.8748` at `1%`).

### Exact Root Cause of `1%` > `5%` on Image AUROC vs. `5%` > `1%` on Pixel AUROC

| Metric / Image Group (`384px`) | `1%` Coreset (`k=13,972`) | `5%` Coreset (`k=69,859`) | Delta (`5% - 1%`) | Diagnostic Meaning |
|---|---:|---:|---:|---|
| Mean Score (`20` Normal Dev) | — | — | **`-0.1269`** | Denser normal bank shrinks normal background tail faster. |
| Mean Score (`20` Anomalous Dev) | — | — | **`-0.0795`** | Defect peaks mostly preserve margin; global background drops (`1.2537 → 1.1108`). |
| `0621.JPG` (Hardest Normal) | `1.6884` (FP at `p95`, rank 20) | `1.5218` (TN at `p95`, rank 23) | `-0.1666` | `5%` eliminates both normal FPs at `p95`. |
| `0400.JPG` (2nd Normal) | `1.6673` (FP at `p95`, rank 21) | `1.5348` (TN at `p95`, rank 22) | `-0.1326` | Improves normal calibration margin (`FPR 0.10 → 0.00`). |
| **`056.JPG` (Missing Small SMD)** | `1.5942` (FN, **rank 24**) | `1.4257` (FN, **rank 30**) | **`-0.1685`** | **Sole cause of AUROC drop:** `056.JPG` slips behind `10` normals instead of `4` (`(400-10)/400 = 0.9750` vs. `(400-4)/400 = 0.9900`). |
| Pixel Mean BG / Mean FG | `1.2537 / 1.8467` | `1.1108 / 1.7534` | `-0.1429 / -0.0932` | Wider FG–BG gap pushes `Pixel AUROC` (`0.9752 → 0.9773`) and `AUPRO@0.30` (`0.8748 → 0.8852`). |

**Key takeaway:** With `20` normal × `20` anomalous images (`400` pairs), `1` pair flip = `0.0025` AUROC. The `1.5%` AUROC swing is entirely driven by one subtle borderline sample (`056.JPG`), not systemic degradation in the `5%` bank.

---

## 5. Localization Root-Cause Diagnostics (`384px`, `1%` Coreset)

All pixel metrics (`compute_pixel_metrics`) were verified to include **all `40` `dev_validation` images** (`20` exact all-zero normal masks + `20` non-zero anomaly masks = `60,091,200` total pixels; `97,127` positive defect pixels = **`0.1616%`** overall prevalence; across the 20 anomalous images alone: `0.323%` mean, `0.261%` median, `0.080%` min, `1.167%` max).

### A. Pixel Error Breakdown at Baseline (`sigma=4.0`, `val_p99.5 = 1.43263`)
- **True-Positive Defect Pixels (`anom20` FG):** `88,609 / 97,127` -> **`91.23%` pixel recall** (`fg_median = 1.7589`, `fg_p90 = 2.3608`, `fg_max = 3.4567` vs. `bg_mean = 1.2537`).
- **False-Positive Background Pixels on Normal Images (`norm20`):** `126,643 / 30,045,600` -> **`0.42%` FPR** (`norm20 p99.5 = 1.4269`), proving `val_normal` calibration accurately transfers to unseen normal boards.
- **False-Positive Background Pixels on Anomalous Images (`anom20_bg`):** `2,165,034 / 29,948,473` -> **`7.23%` FPR** (`anom20_bg p99.5 = 2.2750`).
- **Consequence:** Although `91.2%` of defective pixels are detected (`Pixel AUROC = 0.9752`, `AUPRO@0.30 = 0.8770`), `2,291,677` total FP pixels overwhelm `88,609` TP pixels (`25.9:1` ratio -> **Pixel Precision = `0.03723`**, **`Dice = 0.07153`**, **`IoU = 0.03709`**). Roughly **`94.5%` of all pixel false positives** occur in halos surrounding anomalies on the `20` anomalous images rather than on normal boards.

### B. Diagnostic Smoothing & Interpolation Sweep (`dev_validation` Diagnostics Only)

| Diagnostic Variant (`384px 1%`) | Pix AUROC | Pix AP | AUPRO@0.30 | `val_p99.5` Thr | `p99.5` Dice | `p99.5` IoU | `p99.9` Dice | FG Recall@`p99.5` | BG FP Pixels (`p99.5`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `bilinear_sigma4.0_precrop_baseline` | **0.97520** | 0.08510 | 0.87702 | 1.43263 | 0.07153 | 0.03709 | 0.08889 | **0.9123** | 2,291,716 |
| `bilinear_sigma4.0_postcrop_orig_cal` | **0.97520** | 0.08510 | **0.87710** | 1.43254 | 0.07150 | 0.03708 | 0.08887 | **0.9124** | 2,292,975 |
| `bilinear_sigma2.0_postcrop` | 0.97260 | 0.08628 | 0.86972 | 1.44613 | 0.07323 | 0.03801 | 0.09053 | 0.9027 | 2,209,886 |
| `bilinear_sigma1.0_postcrop` | 0.97154 | 0.08662 | 0.86711 | 1.45146 | 0.07374 | 0.03828 | 0.09074 | 0.8995 | 2,185,110 |
| `bilinear_sigma0.0_nosmooth` | 0.97113 | 0.08674 | 0.86641 | 1.45381 | 0.07400 | 0.03842 | 0.09086 | 0.8983 | 2,173,855 |
| `bicubic_sigma0.0_nosmooth` | 0.96711 | **0.08782** | 0.85882 | 1.47538 | **0.07611** | **0.03956** | **0.09237** | 0.8813 | **2,066,786** |
| `nearest_sigma0.0_rawgrid` | 0.96531 | 0.08572 | 0.84491 | 1.47932 | 0.07602 | 0.03951 | 0.09142 | 0.8809 | 2,068,268 |

**Diagnostic insight:** Removing Gaussian smoothing (`sigma = 4.0 → 0.0`) only shifts `Pixel AP` from `0.0851` to `0.0867` while reducing `Pixel AUROC` (`-0.0041`) and `AUPRO@0.30` (`-0.0107`). Thus, Gaussian blur is **not** a bug or dominant bottleneck; rather, it smooths noisy patch peaks beneficially for region detection (`AUPRO`), while `Pixel AP` / `Dice` / `IoU` are fundamentally bounded by the `8×8` stride + `3×3` pooling receptive field relative to sub-percent PCB defects.

![PCB2 Localization Smoothing Diagnostic](figures/phase_2b1/pcb2_localization_smoothing_diagnostic.png)

---

## 6. Metric Verification, Record Parity & Statistical Reliability

- **Score Direction:** Higher anomaly score = higher Euclidean distance to normal memory bank = more anomalous (`dev_anom > dev_norm`).
- **Phase 2A vs. Phase 2B1 Parity:** Verified exact set equality across all **`40` `pcb2` `dev_validation` filenames** (`20` normal + `20` anomalous) between `phase_2a_classical/per_image_dev_scores.csv`, `phase_2b1_patchcore_pcb2/per_image_dev_scores.csv`, and `data/splits/derived/phase_1c/dev_validation.csv`.
- **Stratified Bootstrap 95% Confidence Intervals (`2,000` replicates preserving `20` normal + `20` anomalous per draw):**

| Method (`pcb2` `dev_validation`, `n=40`) | Img ROC AUC | 95% Bootstrap CI | Img AP | 95% Bootstrap CI |
|---|---:|---|---:|---|
| Classical Best (`256px` Config B `IF`) | 0.9450 | `[0.8600, 0.9950]` | 0.9563 | `[0.8975, 0.9952]` |
| Classical Best `OC-SVM` (`384px` Config A) | 0.8925 | `[0.7725, 0.9800]` | 0.9171 | `[0.8344, 0.9819]` |
| PatchCore `256px` `1%` Coreset | 0.9725 | `[0.9150, 1.0000]` | 0.9783 | `[0.9384, 1.0000]` |
| PatchCore `256px` `5%` Coreset | 0.9650 | `[0.9025, 1.0000]` | 0.9716 | `[0.9266, 1.0000]` |
| **PatchCore `384px` `1%` Coreset** | **0.9900** | **`[0.9600, 1.0000]`** | **0.9917** | **`[0.9700, 1.0000]`** |
| PatchCore `384px` `5%` Coreset | 0.9750 | `[0.9100, 1.0000]` | 0.9833 | `[0.9438, 1.0000]` |

**Uncertainty Statement:** Because `pcb2` `dev_validation` contains only `20` normal + `20` anomalous images, individual CIs remain `~4–9` percentage points wide (`95% CI` for `0.9900` overlaps `0.9450` at the margin). Multi-category evaluation (Phase 2B2 across PCB1–PCB4, `160` dev images) is required before declaring statistically decisive model/hyperparameter winners; `final_test` remains strictly reserved for final reporting.

---

## 7. Preprocessing, Resolution & Coordinate Mapping Audit

All `941` `pcb2` development images (`766 + 135 + 40`) have identical native dimensions `(1070, 1404)` `(H×W)`:

| Config | Scale Factor (`max_side / 1404`) | Resized `(H×W)` | Padded `(H×W)` | `layer2` Grid | `1` Patch Step (Orig px) | `3×3` `AvgPool` Footprint (Orig px) | Smallest `pcb2` Defect Coverage |
|---|---:|---|---|---|---|---|---|
| `256px` | `0.1823` | `195×256` | `208×256` | `26×32` | `43.88 × 43.88 px` | `~132 × 132 px` | `056.JPG` (`0.08%`, `~1,209` px) fits inside `~0.6` stride cell |
| `384px` | `0.2735` | `293×384` | `304×384` | `38×48` | `29.25 × 29.25 px` | `~88 × 88 px` | Small missing SMD spans `~1.4` stride cells (`38×48` grid) |

- **Coordinate mapping integrity:** `unpad_and_resize_anomaly_map` cleanly slices `[:resized_hw[0], :resized_hw[1]]` before resizing back to `(1404, 1070)` with zero aspect distortion.
- **Small-defect trade-off:** Scaling `max_side` from `256` to `384` doubled foreground `Pixel AP` (`0.0402 → 0.0851`) and lifted recall (`0.85 → 0.95`). Higher resolution (`512px`) or deeper multi-scale/tiling (`WideResNet-50-2` / sliding patches) is worth testing in Phase 2B2 specifically for tiny `missing` / `scratch` defects like `056.JPG`, subject to `8 GB` VRAM bounds.

---

## 8. Reproducibility Checks & Corrections

- **Reproducibility verification (`pytest`):** Added `test_repeated_feature_extraction_determinism_and_calibration_guards` to `tests/unit/test_patchcore_components.py` verifying repeated `ResNet18FeatureExtractor` output consistency (`atol=1e-6`), full end-to-end map restoration to `(1070, 1404)`, `val_normal` anomaly-rejection, and `final_test` blocking.
- **Test Execution Outcome:** Full `pytest tests/ -v` suite passes (**`19 passed in 5.79s`**; unit + integration + split integrity tests).
- **Code Corrections Policy (Task 8):** **Zero defects requiring production rollback or metric re-runs were found** in `src/circuitsentry/` or `scripts/run_patchcore_pilot.py`; historical Phase 2B1 baseline numbers remain valid and preserved untouched. Two clean non-urgent engineering upgrades (post-crop Gaussian blur and pickle-free string `.npz` metadata) are queued for Phase 2B2.

---

## 9. Limitations & Phase 2B2 Expansion Recommendation

### Remaining Limitations
1. Single-category `pcb2` scope (`20+20` dev samples) cannot establish cross-PCB generalization (`pcb1`–`pcb4` vary in aspect ratio, scale, and board complexity).
2. Unprojected `384`-D coreset selection at `5%` takes `893.8s` (~`15 min`) for one category (~`60 min` across four categories).
3. `ResNet18` may under-detect subtle missing-component/scratch defects (`056.JPG`) relative to `WideResNet-50-2` or `512px`.

### Recommendation for Phase 2B2 (4-Category Expansion)
**RECOMMENDED TO PROCEED TO PHASE 2B2** on `pcb1`, `pcb2`, `pcb3`, and `pcb4` (`dev_validation` only; `final_test` remains strictly locked) with the following targeted upgrades:
1. Add **Johnson–Lindenstrauss `SparseRandomProjection`** (`~128` dims for distance estimation during greedy k-center selection, while storing original `384`-D / `1536`-D vectors in the bank) to cut `5%` coreset runtime by ~3×–5× across 4 categories.
2. Add **AUPRO@0.30** directly to `src/circuitsentry/evaluation/metrics.py` alongside `Pixel AUROC` and `Pixel AP`.
3. Crop bottom/right padding *before* `cv2.GaussianBlur`, calibrate pixel thresholds at original `(H, W)` resolution, and compare `sigma = 4.0` vs. `2.0`, `ResNet18` vs. `WideResNet-50-2`, and canonical `b=9` reweighting cleanly on `dev_validation`.
