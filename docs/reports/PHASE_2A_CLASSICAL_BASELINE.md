# Phase 2A — Classical Computer Vision & Unsupervised Anomaly Detection Baseline

**Project:** CircuitSentry AI  
**Date:** 2026-12-27  
**Configuration:** `configs/experiments/phase_2a_classical.yaml` (`seed = 42`)  
**Runner Script:** `scripts/run_classical_cv_baselines.py`  
**Evaluation Partition:** `dev_validation` (`20` normal + `20` anomalous per category; `final_test` strictly locked and never accessed)

---

## 1. Experiment Objective

Establish a reproducible, leakage-free **image-level** anomaly-detection baseline on VisA `pcb1`–`pcb4` using deterministic handcrafted computer-vision features and classical unsupervised detectors (`Isolation Forest` and `One-Class SVM`), quantifying how much anomaly discrimination is achievable without deep learning or pretrained weights.

---

## 2. Feature Extraction Design

Two deterministic feature configurations were evaluated independently per category (`src/circuitsentry/feature_extraction/classical.py`):

- **Configuration A (`config_a_color_texture`, `120` dimensions):**
  - **HSV Color Histograms (`48` dims):** L1-normalized 1D histograms (`16` bins per channel: `H ∈ [0, 180)`, `S ∈ [0, 256)`, `V ∈ [0, 256)`).
  - **Grayscale Intensity & Gradient Statistics (`14` dims):** `mean`, `std`, `min`, `max`, `p05`, `p25`, `p50`, `p75`, `p95`, `skewness`, `excess_kurtosis`, `Laplacian variance`, `Sobel magnitude mean`, `Sobel magnitude std`.
  - **Local Binary Pattern (LBP) Texture Histograms (`58` dims):** `2×2` spatial grid of fine uniform LBP (`P=8, R=1`, `4 × 10 = 40` bins) plus global coarse uniform LBP (`P=16, R=2`, `18` bins).
- **Configuration B (`config_b_color_texture_hog`, `876–3,288` raw dimensions):**
  - All `120` Config A features **plus** HOG gradient descriptors (`orientations=9`, `pixels_per_cell=(32, 32)`, `cells_per_block=(2, 2)`, `block_norm="L2-Hys"`).
  - Because aspect-preserving resizing yields category-specific `(H', W')`, HOG dimensions vary cleanly per category while staying constant within each category (`pcb1/pcb2` `256px`: `1,380` raw dims; `pcb3` `256px`: `876`; `pcb4` `256px`: `1,380`; `384px`: `3,288` for `pcb1/2/4` and `2,496` for `pcb3`).

---

## 3. Preprocessing Decisions

- **Aspect-Preserving Resizing (`src/circuitsentry/preprocessing/classical.py`):** Images were scaled so the longer side matched `max_side ∈ {256, 384}` using `cv2.INTER_AREA`, preserving native aspect ratios (`195×256` / `293×384` for `pcb1/pcb2`, `157×256` / `236×384` for `pcb3`, `208×256` / `312×384` for `pcb4`) without geometric stretching.
- **Independent Category Modeling:** Models were fitted separately per PCB category (`pcb1`–`pcb4`) without mixing boards or backgrounds.

---

## 4. Algorithm Configurations & PCA Dimensionality

- **Scaling & PCA (`train_core`-only fit):**
  - **Config A:** `StandardScaler` (`120` dims retained, `use_pca = false`).
  - **Config B:** `StandardScaler` followed by `PCA(n_components=0.95, svd_solver="full", random_state=42)` fitted exclusively on `train_core`:
    - `256px`: `pcb1`: `1,380 → 272` (`95.04%` var), `pcb2`: `1,380 → 280` (`95.01%`), `pcb3`: `876 → 220` (`95.02%`), `pcb4`: `1,380 → 273` (`95.03%`).
    - `384px`: `pcb1`: `3,288 → 420` (`95.03%`), `pcb2`: `3,288 → 439` (`95.01%`), `pcb3`: `2,496 → 384` (`95.01%`), `pcb4`: `3,288 → 422` (`95.00%`).
- **Unsupervised Detectors:**
  - `IsolationForest(n_estimators=300, max_samples="auto", contamination="auto", random_state=42)`
  - `OneClassSVM(kernel="rbf", nu=0.05, gamma="scale")`
- **Anomaly-Score Convention:** Negated `-detector.decision_function(X)` so **higher score = more anomalous** for both algorithms (not calibrated probabilities).

---

## 5. Training, Calibration & Data-Access Guard

- **Training:** Exclusively on normal `train_core` (`pcb1`: 768, `pcb2`: 766, `pcb3`: 769, `pcb4`: 768).
- **Threshold Calibration:** Candidate operating thresholds (`p95`, `p97.5`, `p99`) computed strictly from `val_normal` (`135–136` normal images/category).
- **`final_test` Lock:** Enforced via `FinalTestAccessError` in `src/circuitsentry/data/splits.py` (`final_test_accessed = false` in `run_metadata.json`).

---

## 6. Per-Category Results (`dev_validation`, `20` Normal + `20` Anomalous / Category)

*Note: Each `dev_validation` category contains only `20` normal and `20` anomalous images (`1` image = `5%` recall/FPR step). Metrics carry small-sample variance and should not be over-interpreted.*

### Best Configuration Highlights & Full Comparison (`p95` Operating Point Shown)

| Cat | Res | Config | Algo | ROC AUC | AP | `p95` Prec | `p95` Recall | `p95` F1 | `p95` FPR | `p95` FNR |
|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| `pcb1` | 256 | A (`CT`) | `IF` | **0.9650** | **0.9719** | 1.0000 | 0.6500 | 0.7879 | 0.0000 | 0.3500 |
| `pcb1` | 256 | A (`CT`) | `OCSVM` | 0.9225 | 0.9437 | 1.0000 | **0.7000** | **0.8235** | 0.0000 | 0.3000 |
| `pcb1` | 256 | B (`CT+HOG`) | `IF` | 0.9225 | 0.9413 | 1.0000 | 0.6000 | 0.7500 | 0.0000 | 0.4000 |
| `pcb1` | 384 | B (`CT+HOG`) | `IF` | 0.8900 | 0.8995 | 1.0000 | 0.4500 | 0.6207 | 0.0000 | 0.5500 |
| `pcb2` | 256 | A (`CT`) | `IF` | 0.7425 | 0.7156 | 0.8000 | 0.6000 | 0.6857 | 0.1500 | 0.4000 |
| `pcb2` | 256 | B (`CT+HOG`) | `IF` | **0.9450** | **0.9563** | 0.8889 | **0.8000** | **0.8421** | 0.1000 | 0.2000 |
| `pcb2` | 384 | A (`CT`) | `OCSVM` | 0.8925 | 0.9171 | 0.7895 | 0.7500 | 0.7692 | 0.2000 | 0.2500 |
| `pcb2` | 384 | B (`CT+HOG`) | `IF` | 0.9375 | 0.9450 | 1.0000 | 0.6500 | 0.7879 | 0.0000 | 0.3500 |
| `pcb3` | 256 | A (`CT`) | `IF` | 0.7075 | 0.7624 | 0.8333 | 0.2500 | 0.3846 | 0.0500 | 0.7500 |
| `pcb3` | 256 | B (`CT+HOG`) | `IF` | 0.7875 | 0.8228 | 0.8889 | 0.4000 | 0.5517 | 0.0500 | 0.6000 |
| `pcb3` | 384 | A (`CT`) | `OCSVM` | 0.6850 | 0.7597 | 0.9000 | **0.4500** | **0.6000** | 0.0500 | 0.5500 |
| `pcb3` | 384 | B (`CT+HOG`) | `IF` | **0.9100** | **0.9261** | 1.0000 | 0.3500 | 0.5185 | 0.0000 | 0.6500 |
| `pcb4` | 256 | A (`CT`) | `IF` | 0.7200 | 0.6488 | 0.5000 | 0.0500 | 0.0909 | 0.0500 | 0.9500 |
| `pcb4` | 256 | B (`CT+HOG`) | `IF` | **0.9000** | **0.8583** | 0.8750 | **0.3500** | **0.5000** | 0.0500 | 0.6500 |
| `pcb4` | 384 | B (`CT+HOG`) | `IF` | 0.8850 | 0.8448 | 0.7778 | **0.3500** | 0.4828 | 0.1000 | 0.6500 |
| `pcb4` | 384 | B (`CT+HOG`) | `OCSVM` | 0.8525 | 0.7854 | 0.5000 | 0.1000 | 0.1667 | 0.1000 | 0.9000 |

*(Complete 32-row results including `p97.5` and `p99` operating points are saved in `artifacts/experiment_runs/phase_2a_classical/results_summary.csv`.)*

![Per-Category ROC AUC and AP Comparison](figures/phase_2a/classical_roc_auc_comparison.png)

---

## 7. Macro-Average Results Across PCB1–PCB4

| Res | Feature Config | Algorithm | Macro AUC | Macro AP | `p95` Prec / Rec / F1 / FPR | `p97.5` Prec / Rec / F1 / FPR | `p99` Prec / Rec / F1 / FPR |
|---:|---|---|---:|---:|---|---|---|
| 256 | Config A (`CT`) | `IF` | 0.7838 | 0.7747 | 0.783 / 0.388 / 0.487 / 0.063 | 0.682 / 0.313 / 0.417 / 0.038 | 0.667 / 0.200 / 0.303 / 0.038 |
| 256 | Config A (`CT`) | `OCSVM` | 0.7988 | 0.8296 | 0.869 / 0.525 / 0.623 / 0.088 | 0.906 / 0.388 / 0.501 / 0.050 | 0.719 / 0.300 / 0.389 / 0.025 |
| **256** | **Config B (`CT+HOG`)** | **`IF`** | **0.8888** | **0.8947** | **0.913 / 0.538 / 0.661 / 0.050** | 0.950 / 0.375 / 0.501 / 0.013 | 1.000 / 0.275 / 0.369 / 0.000 |
| 256 | Config B (`CT+HOG`) | `OCSVM` | 0.8338 | 0.8537 | 0.916 / 0.425 / 0.538 / 0.063 | 0.921 / 0.300 / 0.408 / 0.025 | 1.000 / 0.200 / 0.301 / 0.000 |
| 384 | Config A (`CT`) | `IF` | 0.7875 | 0.7751 | 0.622 / 0.275 / 0.375 / 0.050 | 0.594 / 0.188 / 0.277 / 0.038 | 0.500 / 0.100 / 0.165 / 0.013 |
| 384 | Config A (`CT`) | `OCSVM` | 0.8100 | 0.8347 | 0.851 / 0.513 / 0.622 / 0.088 | 0.862 / 0.413 / 0.532 / 0.063 | 0.732 / 0.275 / 0.366 / 0.013 |
| **384** | **Config B (`CT+HOG`)** | **`IF`** | **0.9056** | **0.9038** | **0.944 / 0.450 / 0.602 / 0.025** | 0.958 / 0.350 / 0.494 / 0.013 | 1.000 / 0.213 / 0.319 / 0.000 |
| 384 | Config B (`CT+HOG`) | `OCSVM` | 0.7981 | 0.7994 | 0.800 / 0.225 / 0.339 / 0.063 | 0.844 / 0.138 / 0.217 / 0.025 | 0.950 / 0.100 / 0.173 / 0.013 |

---

## 8. Runtime & Memory Observations

- **Total End-to-End Sweep Duration (`32` runs):** `764.95s` (`~12.7 min`) on CPU (`8` Windows-visible cores).
- **Peak Traced Python Heap (`tracemalloc`):** `111.45 MB` (`process_peak_rss_mb` unavailable via `ctypes` `psapi` handle in this session).
- **Per-Category Timing:**
  - Feature extraction (`train_core + val_normal + dev_validation` ≈ `944` images/cat): `21.7–30.2s` at `256px`, `33.8–52.3s` at `384px`.
  - Model fit: `0.005–0.008s` (`Config A` OCSVM), `0.20–1.26s` (`Config B` OCSVM), `1.63–2.83s` (`IsolationForest`; one transient `165.19s` spike observed on `pcb1 256px Config B IF`).

---

## 9. Failure Cases & 10. Confusion Matrices

For the highest macro-AUROC configuration (`384px | config_b_color_texture_hog | isolation_forest`):

- **`pcb1` (`p95`):** `TN=20, FP=0, FN=11, TP=9` (`Recall=0.45, FPR=0.00`)
- **`pcb2` (`p95`):** `TN=20, FP=0, FN=7, TP=13` (`Recall=0.65, FPR=0.00`)
- **`pcb3` (`p95`):** `TN=20, FP=0, FN=13, TP=7` (`Recall=0.35, FPR=0.00`)
- **`pcb4` (`p95`):** `TN=18, FP=2, FN=13, TP=7` (`Recall=0.35, FPR=0.10`)

![Score Distributions and Confusion Matrices](figures/phase_2a/classical_score_distributions_and_cm.png)
![Representative Failure Cases](figures/phase_2a/classical_failure_examples.png)

### Failure Analysis
- **Dominant False Negatives (`44/80` anomalies missed at `p95`):** Small, localized defects (`melt` in `pcb1` [5 FN], `pcb2` [3 FN], `pcb3` [7 FN]; `scratch` [6 FN across `pcb1–pcb3`]; subtle `damage`/`dirt`/`extra` in `pcb4`) produce negligible perturbations in global image histograms or `32×32`-cell PCA-compressed HOG vectors.
- **False Positives (`pcb4` `0208.JPG`, `0320.JPG`):** Normal `pcb4` boards with moderate orientation/brightness shifts on dark felt exceeded `val_normal p95`.
- **Calibration Gap:** Notice `dev_anom` scores are meaningfully higher than `dev_norm` (Macro AUROC `0.9056`), yet `val_p95` sits above roughly half of anomalous scores—showing that global feature variance on normal boards (rotation flips, lighting jitter) masks subtle defect score shifts at strict low-FPR thresholds.

---

## 11. Feature Diagnostics (`dev_validation` Separation)

Univariate Cohen's *d* (`anomaly - normal` on `dev_validation`, `256px` Config A, `feature_diagnostics_top_cohens_d.csv`) highlights why Config A worked best on `pcb1` (`AUC=0.9650`) and struggled on `pcb3`/`pcb4`:
- `pcb1`: `lbp_fine_g3_b3` (`d=+2.10`), `lbp_fine_g0_b4` (`d=-2.04`), `hsv_V_1` (`d=-1.93`) — missing large silver transducer cans strongly alters local quadrant texture and brightness histograms.
- `pcb2`: `gray_p95` (`d=+1.84`), `hsv_V_13` (`d=+1.71`), `gray_kurt` (`d=-1.63`).
- `pcb3`: `lbp_fine_g1_b4` (`d=+1.58`), `hsv_V_7` (`d=-1.46`) — weaker separation because tiny defects occupy <0.3% of the green-mat image.
- `pcb4`: `gray_lap_var` (`d=+1.52`), `lbp_fine_g3_b4` (`d=-1.37`) — global exposure jitter competes with defect signals.

---

## 12. Limitations

1. **Image-Level Only (No Spatial Defect Localization):** Handcrafted global/grid summaries cannot output pixel-level anomaly heatmaps.
2. **Low Recall at Strict Normal-Calibrated Thresholds:** Even the best classical setup (`384px` Config B IF, Macro AUC `0.9056`) achieves only `0.450` macro recall at `val_p95` (`0.538` at `256px`), missing ~46–55% of subtle industrial defects.
3. **High Variance on `dev_validation` (`20+20` / cat):** Single-sample flips change category recall/FPR by `5%`.
4. **Pose & Exposure Sensitivity:** `180°` flips (`pcb1`/`pcb2`) and illumination spread (`pcb4`) inflate normal feature variance.

---

## 13. Comparison: Configuration A vs. Configuration B

- **Ranking Performance:** Adding HOG (`Config B` + PCA) substantially outperformed `Config A` on **Isolation Forest** (`256px`: `0.7838 → 0.8888`; `384px`: `0.7875 → 0.9056` Macro AUC), especially on `pcb2` (`+0.203` at 256px), `pcb3` (`+0.150` at 384px), and `pcb4` (`+0.195` at 384px), because missing/bent components alter local edge-orientation distributions.
- **Algorithm Behavior:** `OneClassSVM` performed better than `IsolationForest` on low-dimensional `Config A` (`120` dims: `0.8100` vs `0.7875` at `384px`), but degraded sharply on higher-dimensional `Config B` (`384px`, `384–439` PCA dims: `0.7981` AUC, `0.225` `p95` recall), whereas `IsolationForest` scaled cleanly to `~420` PCA components.
- **Resolution Effect (`256px` vs `384px`):** `384px` improved `Config B` `IsolationForest` Macro AUC (`0.8888 → 0.9056`) and lowered `p95` FPR (`0.050 → 0.025`), though `256px` retained higher `p95` recall (`0.538` vs `0.450`).

---

## 14. Recommendations for Next Phase

1. **Preserve Classical Baseline as Reference Benchmark:** Lock `256px`/`384px` `Config B (CT+HOG) + IsolationForest` as the Phase 2A classical benchmark (`0.889–0.906` Macro AUC, `0.45–0.54` `p95` recall, zero pixel localization).
2. **Proceed to Patch-Level Deep Feature Anomaly Detection Candidates (Phase 2B / 3):** Investigate spatially localized multi-scale representations (such as candidate **PatchCore** and **PaDiM** approaches, using `train_core` + `val_normal` + `dev_validation`) to address the two core classical failure modes:
   - Detecting tiny localized defects (`melt`, `scratch`, `0.05%` area) without washing them out in global histograms.
   - Producing pixel-level anomaly heatmaps evaluated via **Pixel-AUROC** and **AUPRO**.
3. **Keep `final_test` Strictly Locked:** Continue holding `final_test` untouched until candidate deep-learning configurations are finalized.
