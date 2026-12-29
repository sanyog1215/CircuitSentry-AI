# Phase 2C.1 — PaDiM–PatchCore Comparison Reconciliation & Model-Selection Preparation

**Project:** CircuitSentry AI  
**Date:** 2026-12-27  
**Scope:** Reconciled comparative analysis across **Phase 2A (Classical CV)**, **Phase 2B2 (PatchCore)**, and **Phase 2C (PaDiM)** on **`pcb1`–`pcb4` `dev_validation`** (`160` dev images total), plus pre-registration plan for the locked **`final_test`** benchmark (`ADR-001`).  
**Compliance:** Zero new model training; **`final_test` (`641` images) was never accessed**; all historical Phase 2A, 2B, and 2C artifacts preserved intact; reconciled outputs stored under `artifacts/experiment_runs/phase_2c_1_reconciliation/`.

---

## 1. Reconciled PaDiM Regularization Selection (`lambda = 0.001` vs. `0.01`)

### Root Cause of `lambda = 0.01` Selection in Phase 2C Unified Tables
- In `configs/experiments/phase_2c_padim_four_category.yaml`, `primary_reg_lambda` was predeclared as `0.01` (canonical PaDiM default) prior to running evaluation, and `build_unified_comparison()` filtered strictly on `primary_reg_lambda == 0.01`.
- Meanwhile, `reg_lambdas: [0.001, 0.01, 0.1]` was evaluated in the exact same execution loop (`scripts/run_padim_four_categories.py`, `seed = 42`), using identical extracted ResNet18 features, identical `val_normal` score/pixel quantile calibration, identical `dev_validation` records, and identical pixel masks (`all_padim_runs.csv`, `regularization_ablation.csv`).
- Direct recomputation of image ROC AUC and AP from saved `per_image_dev_scores.csv` matched `regularization_ablation.csv` to `1e-5` across all `8` `(category × dimension)` pairs (`all_recomputations_match = true`).

### Empirical Regularization Summary
Because median per-location feature variance in `pcb1` is `0.001371`, `lambda = 0.001` matches the natural covariance scale and improves macro performance over canonical `lambda = 0.01` across both `100`-D (`0.91562 vs. 0.91062` AUC) and `128`-D (`0.93625 vs. 0.93125` AUC), while preserving `0` Cholesky failures in `float64`. Both `lambda = 0.001` and `lambda = 0.01` are retained in the reconciled comparison tables below.

---

## 2. Reconciled Unified Model-Comparison Tables (`dev_validation`, `pcb1`–`pcb4`)

*All metrics use identical `40`-image per-category `dev_validation` sets (`20` normal + `20` anomalous), `val_normal`-calibrated thresholds, and `1/4` equal category macro weighting.*

### A. Macro Averages (`4` Categories, `160` Total Dev Images)

| Model Family | Basis | Img AUC | Img AP | `p95` Rec | `p95` FPR | `p95` FNR | `p95` F1 | `p99` F1 | Pix AUC | Pix AP | AUPRO@0.30 | `p99.5` Dice / IoU |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Classical Fixed (`384px` CT+HOG `IF`) | Single fixed classical pipeline | 0.90562 | 0.90384 | 0.4500 | **0.0250** | 0.5500 | 0.60246 | 0.31927 | — | — | — | — |
| Classical Best-Per-Cat (Phase 2A) | Per-category max across 8 configs | 0.93000 | 0.92816 | 0.5375 | 0.0375 | 0.4625 | 0.66213 | 0.37515 | — | — | — | — |
| **PatchCore `1%` (`ResNet18` `384px`)** | Predeclared primary (`JL-128`, `raw_max`) | **0.97875** | 0.98058 | **0.9125** | 0.0750 | **0.0875** | **0.91743** | 0.87414 | 0.98514 | **0.43690** | 0.89855 | `0.16437 / 0.09163` |
| **PatchCore `5%` (`ResNet18` `384px`)** | Predeclared primary (`JL-128`, `raw_max`) | 0.97750 | **0.98107** | 0.9000 | 0.0750 | 0.1000 | 0.90996 | **0.88458** | **0.98792** | 0.43670 | **0.90830** | `0.16220 / 0.09011` |
| **PaDiM `128-D` (`λ = 0.001`)** | Best `dev_validation` PaDiM | 0.93625 | 0.93001 | 0.6375 | **0.0250** | 0.3625 | 0.75346 | 0.54449 | 0.98627 | 0.33499 | 0.87232 | `0.17225 / 0.09604` |
| PaDiM `128-D` (`λ = 0.01`) | Canonical default `λ=0.01` | 0.93125 | 0.92698 | 0.6500 | 0.0500 | 0.3500 | 0.74690 | 0.54058 | 0.98506 | 0.32153 | 0.86676 | **`0.19241 / 0.10974`** |
| PaDiM `100-D` (`λ = 0.001`) | Dim ablation + best `λ` | 0.91562 | 0.91702 | 0.6000 | 0.0875 | 0.4000 | 0.68708 | 0.58429 | 0.98528 | 0.34815 | 0.86036 | `0.16897 / 0.09436` |
| PaDiM `100-D` (`λ = 0.01`) | Predeclared Phase 2C baseline | 0.91062 | 0.91348 | 0.5750 | 0.0500 | 0.4250 | 0.67976 | 0.56978 | 0.98390 | 0.31603 | 0.85461 | `0.18756 / 0.10702` |

### B. Per-Category Reconciled Key Variants (`Img AUC` / `p95 F1` / `AUPRO@0.30`)

| Category | Classical Fixed (`384px` CT+HOG `IF`) | PatchCore `1%` | PatchCore `5%` | PaDiM `128-D` (`λ=0.001`) | PaDiM `128-D` (`λ=0.01`) | PaDiM `100-D` (`λ=0.001`) | PaDiM `100-D` (`λ=0.01`) |
|---|---|---|---|---|---|---|---|
| `pcb1` | `0.8900 / 0.6207 / —` | `0.9600 / 0.8947 / 0.9512` | **`0.9625 / 0.8947 / 0.9550`** | `0.9325 / 0.6875 / 0.9201` | `0.9225 / 0.5807 / 0.9096` | `0.9075 / 0.6875 / 0.9160` | `0.9000 / 0.6000 / 0.9073` |
| `pcb2` | `0.9375 / 0.7879 / —` | `0.9725 / 0.9500 / 0.8620` | **`0.9750 / 0.9500 / 0.8798`** | `0.9200 / 0.7097 / 0.8249` | `0.9275 / 0.7879 / 0.8230` | `0.8825 / 0.5517 / 0.8453` | `0.8375 / 0.5000 / 0.8423` |
| `pcb3` | `0.9100 / 0.5185 / —` | **`0.9825 / 0.8947`** / `0.9460` | `0.9725 / 0.8649` / **`0.9570`** | `0.9300 / 0.6667 / 0.9251` | `0.9125 / 0.6667 / 0.9211` | `0.8900 / 0.6000 / 0.9074` | `0.9175 / 0.6667 / 0.9114` |
| `pcb4` | `0.8850 / 0.4828 / —` | **`1.0000`** / `0.9302` / `0.8349` | **`1.0000`** / `0.9302` / **`0.8415`** | `0.9625 / 0.9500 / 0.8192` | `0.9625` / **`0.9524`** / `0.8134` | `0.9825 / 0.9091 / 0.7727` | `0.9875` / **`0.9524`** / `0.7574` |

*(Full 8-model × 4-category metrics are persisted in `artifacts/experiment_runs/phase_2c_1_reconciliation/reconciled_model_comparison_per_category.csv`.)*

---

## 3. Normalized Runtime, Memory & Resource Audit

Auditing timing code in `run_classical_cv_baselines.py`, `run_patchcore_four_categories.py`, and `run_padim_four_categories.py` reveals critical boundary distinctions:
1. **Cached-Feature Fit vs. End-to-End Preparation:** Phase 2B2 `coreset_sec` (`30.69s` / `224.15s`) and Phase 2C `fit_sec` (`0.82–1.00s`) **exclude** `train_core` CNN feature extraction (`~12.2–12.3s/category`). True **end-to-end preparation time (`train_feat_sec + cached_fit_sec`)** makes PaDiM `128-D` **`3.27×`** faster than PatchCore `1%` (`13.16s` vs. `43.02s`), not `31×`, and **`18.0×`** faster than PatchCore `5%` (`236.49s`), not `224×`.
2. **Classical Feature Timing:** Phase 2A timed combined feature extraction across `train_core + val_normal + dev_validation`; table below allocates `train_core` proportionally (`N_train / (N_train + N_val + 40)`).
3. **Inference Scoring Latency Boundary:** Both Phase 2B2 and Phase 2C `dev_per_image_ms` measure `dev_feat + GPU NN/Mahalanobis scoring` (`batch_size=16` extraction + vectorized scoring) **excluding** optional CPU OpenCV map upsampling/Gaussian blur. (In Phase 2B2, `predict_patch_nn` computed both `raw_max` and `b=9` reweighting in one pass, making raw-only inference slightly faster than `21.10 ms`.)

| Model Family (`4`-Cat Macro Mean / Category) | `train_feat_sec` (s) | `cached_fit_sec` (s) | **`e2e_prep_sec`** (s) | Infer Score (`ms/img`) | Peak GPU Alloc (MB) | Peak GPU Reserved (MB) | Suite Peak `tracemalloc` (MB) | Persisted State (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Classical Fixed (`384px` CT+HOG `IF`, CPU) | ~38.86 (est.) | 2.60 | ~41.46 | 50.62 | 0.0 | 0.0 | 111.45 | — |
| Classical Best-Per-Cat (`256/384px`, CPU) | ~25.43 (est.) | 2.24 | ~27.67 | 33.12 | 0.0 | 0.0 | 111.45 | — |
| **PatchCore `1%` (`384px` JL-128)** | 12.33 | 30.69 | **43.02** | 21.10 | 1,374.5 | 2,285.5 | 5,594.0 | **19.70** |
| **PatchCore `5%` (`384px` JL-128)** | 12.33 | 224.15 | 236.49 | 39.62 | 2,699.5 | 4,276.5 | 5,594.0 | 98.51 |
| PaDiM `128-D` (`λ=0.001`, `fp64` state) | 12.18 | 0.98 | **13.16** | 17.34 | 1,576.4 | 1,991.0 | 5,865.2 | 220.71 |
| PaDiM `128-D` (`λ=0.01`, `fp64` state) | 12.18 | 1.00 | 13.18 | **17.07** | 1,576.4 | 1,991.0 | 5,865.2 | 220.71 |
| PaDiM `100-D` (`λ=0.001`, `fp64` state) | 12.18 | **0.82** | **13.00** | **16.24** | **1,164.1** | 1,552.0 | 5,865.2 | 135.00 |
| PaDiM `100-D` (`λ=0.01`, `fp64` state) | 12.18 | 0.88 | 13.06 | 16.25 | 1,166.9 | **1,502.0** | 5,865.2 | 135.00 |

---

## 4. Evaluation Consistency & Fairness Verification

Verified programmatically (`artifacts/experiment_runs/phase_2c_1_reconciliation/fairness_and_reconciliation_audit.json`):
- **Record Parity:** Exact `100%` filename and `image_label` equality across all `160` `dev_validation` records (`20+20 × 4`), `543` `val_normal` records, and `3,071` `train_core` records among Phase 1C splits, Phase 2A, Phase 2B2, and Phase 2C.
- **Pixel Population Parity:** Verified `compute_pixel_metrics` and `compute_aupro` evaluated all `40` dev images per category (all `20` all-zero normal masks + `20` anomalous masks).
- **Threshold & Split Isolation:** Image (`val_scores`) and original-scale pixel (`val_orig`) thresholds calibrated strictly on `val_normal`; official `pcb_1cls.csv` SHA-256 unchanged (`8e5bc230...6016`); `final_test` untouched.
- **Classical Oracle Caveat Identified:** Earlier tables compared single fixed PatchCore/PaDiM configs against *per-category oracle selection* across 8 Phase 2A classical configs (`0.9300` AUC). Fair single-pipeline Classical performance (`384px Config B IF`) is **`0.90562`** AUC (`0.4500` `p95` recall).

---

## 5. Multi-Dimensional Model-Selection Scorecard

*Dimensions are kept strictly separate rather than collapsed into an arbitrary composite score.*

| Candidate | A. Image-Level Detection (`AUC / AP / p95 Rec / p95 FPR / Calib Stability`) | B. Pixel-Level Localization (`PixAUC / PixAP / AUPRO / p99.5 Dice / IoU`) | C. Engineering Profile (`E2E Prep / Infer / State / VRAM / Repro`) |
|---|---|---|---|
| **PatchCore `1%` (`raw_max`)** | **Strongest overall:** `0.9788 / 0.9806 / 0.9125 / 0.075`; consistent recall (`0.85–1.00`) across all 4 PCBs | **Strong:** `0.9851 / 0.4369 / 0.8986 / 0.164 / 0.092` | **Best deep balance:** `43.0s` prep, `21.1 ms/img`, tiny **`19.7 MB`** bank, `1.37 GB` VRAM, deterministic (`seed=42`) |
| **PatchCore `5%` (`raw_max`)** | **Co-leader:** `0.9775 / 0.9811 / 0.9000 / 0.075`; highest `p99 F1` (`0.8846`) | **Strongest region & pixel ranking:** **`0.9879`** / `0.4367` / **`0.9083`** / `0.162 / 0.090` | Heavier build (`236.5s` prep, `39.6 ms/img`, `98.5 MB` bank, `2.70 GB` VRAM), deterministic (`seed=42`) |
| **PaDiM `128-D` (`λ=0.001`)** | Moderate-Strong (`0.9363 / 0.9300`), best `p95 FPR` (`0.025`), but lower `p95 Rec` (`0.638`) due to positional shift sensitivity | Good (`0.9863 / 0.3350 / 0.8723 / 0.172 / 0.096`), trails PatchCore by `-0.036` AUPRO and `-0.102` PixAP | **Fastest fit & scoring:** `13.2s` prep, `17.3 ms/img`, `1.58 GB` VRAM, largest persisted state (`220.7 MB` `fp64`), `0` Cholesky fails |
| **Classical Fixed (`384px` CT+HOG `IF`)** | Weak recall (`0.9056 / 0.9038 / 0.4500 Rec / 0.025 FPR`) — misses tiny PCB3/PCB4 anomalies | Not supported (`N/A`) | CPU-only (`~41.5s` prep, `50.6 ms/img`, `0` VRAM, `111 MB` RAM) |

---

## 6. Model-Selection Recommendation & Remaining Uncertainty

1. **Recommended Primary Model Family:** **PatchCore (`ResNet18`, `384px`, `128`-D JL Coreset, `raw_max`, post-crop `sigma = 4.0`)**
   - **Primary Efficiency + Image Detection Preset (`1%` Coreset):** Highest macro Image AUC (`0.9788`), `p95` Recall (`0.9125`), and `p95` F1 (`0.9174`), with a compact `19.7 MB/category` memory bank and `21.1 ms/img` scoring latency.
   - **Localization Sensitivity / Precision Variant (`5%` Coreset):** Co-evaluated alongside `1%` (`AUPRO@0.30 = 0.9083`, `Pixel AUROC = 0.9879`) to verify whether denser normal coverage helps on the larger `641`-image `final_test` set.
2. **Recommended Secondary Baseline:** **PaDiM `128-D` (`reg_lambda = 0.001`, `float64` Cholesky, `sigma = 4.0` post-crop)** — retained for the final benchmark as the best-calibrated probabilistic-Gaussian baseline (`0.9363` dev AUC, fastest `13.2s` E2E prep) alongside **Fixed Classical (`384px` Config B `IF`)** for historical continuity.
3. **Remaining Uncertainty:** Development sets have `20` normal + `20` anomalous images per category (`±4–10%` 95% bootstrap CI widths; e.g., PatchCore `1%` `0.9788` vs. `5%` `0.9775` or PaDiM `λ=0.001` `0.9363` vs. `λ=0.01` `0.9313` cannot be declared statistically distinct from `n = 40` alone). Evaluating frozen presets on `final_test` (`n ≈ 160/category`, `641` total) will resolve these margins without post-hoc tuning.

---

## 7. Final-Test Protocol Readiness & Pre-Registered Benchmark Plan (`ADR-001`)

### Protection Status Verified
- `final_test.csv` (`641` images: `321` normal + `320` anomaly across `pcb1`–`pcb4`) and `excluded_near_duplicates.csv` (`1` image: `pcb1/Data/Images/Normal/0187.JPG`, `ND-PCB1-CROSS-01`) remain completely unaccessed during Phases 2A–2C.1.
- Official source split `data/splits/pcb_1cls.csv` SHA-256 (`8e5bc230f7108577d57a7c4aa8ab34e6684232a3c5a05eaf3e4739fb6dca6016`) remains unchanged.

### Pre-Registered Frozen Benchmark Specification (Ready Upon Phase 3 Approval)
- **Dataset Scope:** One-time read-only evaluation on locked `final_test` (`641` clean images), plus a **separate read-only sensitivity diagnostic** restoring `pcb1/0187.JPG` (`642` images) per `ADR-001` Section 4 (zero model/threshold changes permitted afterward).
- **Shared Backbone & Preprocessing:** Frozen `torchvision.models.resnet18` (`ResNet18_Weights.IMAGENET1K_V1`, file `resnet18-f37072fd.pth`, `46,830,571` bytes, SHA-256 `f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec`), `layer2 + layer3` with `AvgPool2d(3,1,1)` (`384`-D `float32`), aspect-preserving `384px` `max_side` (`pad_multiple=16`), ImageNet normalization (`mean=[0.485,0.456,0.406]`, `std=[0.229,0.224,0.225]`).
- **Frozen Configurations to Evaluate (`seed = 42`, independent models per category fitted strictly on `train_core`):**
  1. **PatchCore `1%` (Primary):** `coreset_ratio=0.01`, `projection_type=SparseRandomProjection`, `projection_dim=128`, exact `torch.cdist` (`chunk=4096`), `reweighting_enabled=False` (`raw_max`), post-crop `gaussian_sigma=4.0`.
  2. **PatchCore `5%` (High-Coverage Variant):** Identical except `coreset_ratio=0.05`.
  3. **PaDiM `128-D` (Secondary Gaussian Baseline):** `n_random_dims=128`, `reg_lambda=0.001` (pre-registered best dev setting; optionally also log canonical `λ=0.01`), `float64` covariance + Cholesky (`jitter_schedule=(1e-5,1e-4,1e-3,1e-2)`), post-crop `gaussian_sigma=4.0`, `score=max(anomaly_map)`.
  4. **Classical Benchmark Continuity Baseline:** Fixed `384px` `config_b_color_texture_hog` + `PCA (0.95)` + `IsolationForest(n_estimators=300, random_state=42)`.
- **Calibration Policy (Frozen):** Image thresholds (`p95`, `p97.5`, `p99`, `p99.5`) and original-scale pixel thresholds (`p99`, `p99.5`) calibrated **strictly on `val_normal`** (identical thresholds already verified, never updated from `final_test`).
- **Evaluation Metrics:** Image ROC AUC, Image AP, operating-point Precision/Recall/F1/FPR/FNR & confusion matrices, Pixel AUROC, Pixel AP, **AUPRO@0.30**, Dice, IoU (all normal all-zero masks included), and `2,000`-replicate image-level stratified bootstrap 95% CIs.
- **Expected Artifacts:** Final benchmark metrics, bootstrap CIs, per-image `final_test` predictions, near-duplicate `0187.JPG` sensitivity delta, visual failure/overlay panels, and `PHASE_3_FINAL_BENCHMARK.md` (custom-holdout comparability caveat clearly stated per `ADR-001`).
