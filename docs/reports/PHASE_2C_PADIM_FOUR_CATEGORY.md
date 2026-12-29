# Phase 2C — PaDiM Implementation & Four-Category Comparative Evaluation

**Project:** CircuitSentry AI  
**Date:** 2026-12-27  
**Configuration:** `configs/experiments/phase_2c_padim_four_category.yaml` (`seed = 42`)  
**Runner Script:** `scripts/run_padim_four_categories.py`  
**Evaluation Scope:** Exploratory development evaluation across **`pcb1`**, **`pcb2`**, **`pcb3`**, and **`pcb4`** (`dev_validation` only: `20` normal + `20` anomalous images per category = `160` total dev images). **`final_test` was never accessed.**

---

## 1. PaDiM Architecture & Deviations from Canonical PaDiM

- **Implemented Architecture (`src/circuitsentry/anomaly_detection/padim.py`):**
  - Independent spatial multivariate Gaussian models fitted strictly from normal `train_core` images per PCB category.
  - At every `(H2 × W2)` grid position `(i, j)`, estimates sample mean $\mu_{ij}$ and regularized covariance $\Sigma_{\text{reg},ij} = \Sigma_{ij} + \lambda I_d$, factorizes via Cholesky ($\Sigma_{\text{reg},ij} = L_{ij} L_{ij}^T$) in `float64`, and scores query patches using triangular solves (`torch.linalg.solve_triangular`).
- **Explicit Deviations from Canonical PaDiM (Defard et al., ICPR 2020):**
  1. **Shared PatchCore Feature Representation (`layer2 + layer3`, `384`-D with `AvgPool2d(3,1,1)`):** Uses the exact `384`-D pooled `layer2+layer3` ResNet18 representation from Phase 2B2 (`H2 × W2` stride-8 grid) rather than canonical unpooled `layer1+layer2+layer3` (`448`-D at stride-4) for direct apples-to-apples comparison against PatchCore on identical preprocessing and features.
  2. **Numerical Precision:** Performs mean/covariance accumulation and Cholesky factorization in `float64` (instead of `float32` explicit matrix inversion) with logged jitter escalation if `cholesky_ex` returns `info != 0`.
  3. **Aspect-Preserving Preprocessing:** Uses `384px` aspect-preserving resize + mod-16 padding with post-crop Gaussian blur (`smooth_after_crop=True`).

---

## 2. Backbone & Pretrained Weights

- **Backbone:** Frozen `torchvision.models.resnet18` (`ResNet18FeatureExtractor`, `0` trainable parameters, `.eval()`, `@torch.no_grad()`).
- **Official Pretrained Weights:** `ResNet18_Weights.IMAGENET1K_V1` (`resnet18-f37072fd.pth`, `46,830,571` bytes, SHA-256 `f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec`).

---

## 3. Feature Construction & 4. Random Dimension Selection

- **384-D Aligned Grid:** `pcb1`: `38×48` (`1,824` positions), `pcb2`: `38×48` (`1,824`), `pcb3`: `30×48` (`1,440`), `pcb4`: `40×48` (`1,920`).
- **Seeded Channel Subsampling (`select_random_feature_indices`, `seed = 42`):** Fixed deterministic selection without replacement (`d = 100` primary, `d = 128` ablation) from `384` channels; exact indices saved in `artifacts/experiment_runs/phase_2c_padim_four_category/feature_dimension_selection.json`. (PCA was intentionally not substituted.)

---

## 5. Gaussian Modeling & 6. Covariance Regularization

For each spatial location `(i, j)` across `N ∈ {766, 768, 769}` normal `train_core` images:
- Sample covariance $\Sigma_{ij} = \frac{1}{N - 1}\sum_n (x_{n,ij} - \mu_{ij})(x_{n,ij} - \mu_{ij})^T$ accumulated in `float64`.
- **Empirical Variance Scale:** Observed raw feature diagonal variance in `pcb1` had median `0.001371` (`min = 0.0`, `max = 0.40016`).
- **Cholesky & Jitter Audit:** Across all **`24`** `(category × dim × lambda)` fits (`float64`), **`initial_cholesky_failures = 0`**, **`final_cholesky_failures = 0`**, **`jitter_events = 0`**, and `max_added_jitter = 0.0`.

| Random Dims | `reg_lambda` | Macro Img AUC | Macro Img AP | Macro `p95` F1 (`Rec / FPR`) | Macro Pix AUC | Macro Pix AP | Macro AUPRO@0.30 |
|---:|---:|---:|---:|---|---:|---:|---:|
| `100` | **`0.001`** | **0.91562** | **0.91702** | **0.68708 (`0.600 / 0.088`)** | **0.98528** | **0.34815** | **0.86036** |
| `100` | `0.010` | 0.91062 | 0.91348 | 0.67976 (`0.575 / 0.050`) | 0.98390 | 0.31603 | 0.85461 |
| `100` | `0.100` | 0.86188 | 0.86020 | 0.61558 (`0.488 / 0.038`) | 0.97621 | 0.21955 | 0.80802 |
| `128` | **`0.001`** | **0.93625** | **0.93001** | **0.75346 (`0.638 / 0.025`)** | **0.98627** | **0.33499** | **0.87232** |
| `128` | `0.010` | 0.93125 | 0.92698 | 0.74690 (`0.650 / 0.050`) | 0.98506 | 0.32153 | 0.86676 |
| `128` | `0.100` | 0.88562 | 0.89066 | 0.69500 (`0.575 / 0.050`) | 0.97832 | 0.23844 | 0.82522 |

**Regularization & Dimension Finding:** Because median feature variance is `~0.0014`, conservative `lambda = 0.001` matches the natural scale best and wins across both `100`-D and `128`-D, while `lambda = 0.10` (`~73×` median variance) over-shrinks covariances toward spherical identity and degrades every ranking metric. Retaining `d = 128` beats `d = 100` on `pcb1`, `pcb2`, and `pcb3`, lifting Macro Img AUC (`0.9156 → 0.9363` at `lambda = 0.001`).

---

## 7. Mahalanobis-Distance Calculation & 8. Scoring / Post-Crop Smoothing

- Distances are computed without explicit matrix inversion via lower-triangular solves $L_{ij} y = (x_{ij} - \mu_{ij})$ and $d_{ij}(x) = \sqrt{\max(0, \|y\|_2^2)}$. Minimum raw $d^2$ across all batches stayed strictly positive (`0.581–11.389`).
- Maps are bilinearly upsampled, padding cropped cleanly, smoothed post-crop (`sigma ∈ {0.0, 2.0, 4.0}`), resized to each category's native `(H × W)`, and aggregated via spatial maximum (`image_score = max(anomaly_map)`). Thresholds calibrated exclusively on `val_normal`. Scores are non-probabilistic distances.
- **Post-Crop Smoothing (`reg_lambda = 0.01`, `100`-D / `128`-D):** Effects across `sigma ∈ {0, 2, 4}` were small (`±0.005–0.015` Img AUC), with `sigma = 4.0` generally matching or edging `sigma = 0` on AUPRO@0.30 (`pcb3` `0.907 → 0.911`, `pcb4` `0.754 → 0.757`).

---

## 9. Per-Category Results, 10. Macro Averages & 11. Bootstrap CIs (`reg_lambda = 0.01`, `sigma = 4.0`)

*`dev_validation` contains only `20` normal + `20` anomalous images per category (`160` total dev images); bootstrap CIs (`2,000` image-level stratified replicates) highlight limited sample precision.*

| Category | `d` | Img AUC `[95% CI]` | Img AP `[95% CI]` | `p95` Prec / Rec / F1 / FPR | `p95` CM | `p99` F1 | Pix AUC / Pix AP | AUPRO@0.30 | `p99.5` Dice / IoU |
|---|---:|---|---|---|---|---:|---|---:|---|
| `pcb1` | 100 | `0.9000 [0.785, 0.985]` | `0.8898 [0.767, 0.987]` | `0.900 / 0.450 / 0.600 / 0.050` | `[[19,1],[11,9]]` | 0.3846 | `0.9951 / 0.6816` | 0.9073 | `0.3507 / 0.2127` |
| `pcb1` | 128 | `0.9225 [0.815, 0.998]` | `0.8969 [0.777, 0.998]` | `0.818 / 0.450 / 0.581 / 0.100` | `[[18,2],[11,9]]` | 0.5517 | `0.9960 / 0.7323` | 0.9096 | `0.3484 / 0.2110` |
| `pcb2` | 100 | `0.8375 [0.703, 0.938]` | `0.8444 [0.729, 0.945]` | `0.875 / 0.350 / 0.500 / 0.050` | `[[19,1],[13,7]]` | 0.4000 | `0.9774 / 0.0724` | 0.8423 | `0.0812 / 0.0423` |
| `pcb2` | 128 | `0.9275 [0.838, 0.985]` | `0.9409 [0.875, 0.987]` | `1.000 / 0.650 / 0.788 / 0.000` | `[[20,0],[7,13]]` | 0.4615 | `0.9772 / 0.0428` | 0.8230 | `0.0835 / 0.0436` |
| `pcb3` | 100 | `0.9175 [0.820, 0.985]` | `0.9322 [0.859, 0.987]` | `1.000 / 0.500 / 0.667 / 0.000` | `[[20,0],[10,10]]` | 0.5714 | `0.9887 / 0.2813` | 0.9114 | `0.1419 / 0.0764` |
| `pcb3` | 128 | `0.9125 [0.813, 0.985]` | `0.9299 [0.854, 0.987]` | `1.000 / 0.500 / 0.667 / 0.000` | `[[20,0],[10,10]]` | 0.4615 | `0.9905 / 0.2538` | 0.9211 | `0.1639 / 0.0892` |
| `pcb4` | 100 | `0.9875 [0.955, 1.000]` | `0.9876 [0.957, 1.000]` | `0.909 / 1.000 / 0.952 / 0.100` | `[[18,2],[0,20]]` | 0.9231 | `0.9744 / 0.2288` | 0.7574 | `0.1765 / 0.0968` |
| `pcb4` | 128 | `0.9625 [0.873, 1.000]` | `0.9402 [0.817, 1.000]` | `0.909 / 1.000 / 0.952 / 0.100` | `[[18,2],[0,20]]` | 0.6875 | `0.9765 / 0.2572` | 0.8134 | `0.1738 / 0.0952` |
| **Macro** | **100** | **0.9106** | **0.9135** | `0.921 / 0.575 / 0.680 / 0.050` | — | 0.5698 | `0.9839 / 0.3160` | 0.8546 | `0.1876 / 0.1070` |
| **Macro** | **128** | **0.9313** | **0.9270** | `0.932 / 0.650 / 0.747 / 0.050` | — | 0.5406 | `0.9851 / 0.3215` | 0.8668 | `0.1924 / 0.1097` |

*(Note: With best predeclared `reg_lambda = 0.001`, `128`-D reaches Macro Img AUC `0.93625`, Img AP `0.93001`, `p95` F1 `0.75346`, `Pixel AUROC` `0.98627`, and `AUPRO@0.30` `0.87232`.)*

---

## 12. Unified Comparison: Classical Baselines vs. PatchCore vs. PaDiM (`dev_validation`, `4`-Category Macro)

| Model Family (`384px` ResNet18 except Classical) | Img AUC | Img AP | `p95` Rec | `p95` FPR | `p95` F1 | Pix AUC | Pix AP | AUPRO@0.30 | Fit (s) | Infer (ms/img) | Peak VRAM (MB) | State Size (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Classical Best (Phase 2A) | 0.93000 | 0.92816 | 0.5375 | **0.0375** | 0.66213 | N/A | N/A | N/A | 2.24 | 33.12 | 0.0 | — |
| **PatchCore 1%** (Phase 2B2) | **0.97875** | 0.98058 | **0.9125** | 0.0750 | **0.91743** | 0.98514 | **0.43690** | 0.89855 | 30.69 | 21.10 | 1,374.5 | **19.70** |
| **PatchCore 5%** (Phase 2B2) | 0.97750 | **0.98107** | 0.9000 | 0.0750 | 0.90996 | **0.98792** | 0.43670 | **0.90830** | 224.15 | 39.62 | 2,699.5 | 98.51 |
| PaDiM `100`-D (`λ=0.01`) | 0.91062 | 0.91348 | 0.5750 | 0.0500 | 0.67976 | 0.98390 | 0.31603 | 0.85461 | **0.88** | **16.25** | **1,166.9** | 135.00 |
| PaDiM `128`-D (`λ=0.01`) | 0.93125 | 0.92698 | 0.6500 | 0.0500 | 0.74690 | 0.98506 | 0.32153 | 0.86676 | 1.00 | 17.07 | 1,576.4 | 220.71 |

*(Note: Even when comparing PaDiM's strongest predeclared configuration `128-D, lambda=0.001` [`0.93625` Img AUC, `0.87232` AUPRO], PatchCore `1%`/`5%` leads decisively on both image discrimination and pixel/region localization.)*

![Unified Model Comparison](figures/phase_2c/unified_model_comparison.png)

---

## 14. Runtime & Memory

- **Total Phase 2C Suite Runtime (`4` categories × `10` ablation runs = `40` full evaluation passes):** `1,673.97s` (`~27.9 min`), Peak Python `tracemalloc`: `5,865.18 MB`.
- **Per-Category Fit Time:** **`0.63–1.11s`** (`~31×` faster than PatchCore `1%`, `~224×` faster than PatchCore `5%`).
- **Peak GPU Allocated VRAM:** `1,143.4–1,179.1 MB` (`100`-D) and `1,538.2–1,597.2 MB` (`128`-D).
- **Per-Image Inference Latency:** `15.7–18.3 ms/img` (`55–64 FPS`).

---

## 15. Localization Failure Cases & 16. Numerical Limitations

- **Spatial Misalignment & Positional Variance:** Because PaDiM models a separate Gaussian $\mathcal{N}(\mu_{ij}, \Sigma_{ij})$ per fixed grid location, normal PCB translation/rotation shifts widen $\Sigma_{ij}$ near board edges and silkscreen/components. This raises normal tail thresholds (`val_p95 = 7.43–8.64`) and suppresses subtle defects (`pcb1 062.JPG` melt `8.39 < 8.64`, `pcb2 092.JPG` scratch `7.69 < 8.08`, and `pcb4 098.JPG` dirt peak masked by board offset), reducing `p95` macro recall to `0.575–0.650` vs. PatchCore's `0.900–0.913`.
- **Sample-to-Dimension Ratio & Parameter Footprint:** Fitting `d=128` Cholesky covariances from `N ≈ 768` samples (`N/d ≈ 6.0`) leaves non-trivial covariance estimation noise and requires `135–221 MB` state (`float64` per category, `2×` PatchCore `5%` and `11×` PatchCore `1%`).
- **Numerical Precision Note:** `float64` covariance + Cholesky completely eliminated matrix singularity across all `40` fits (`0` Cholesky failures, `0` jitter triggers).

![Four-Category PaDiM Overlays](figures/phase_2c/four_category_padim_overlays.png)

---

## 17. Model-Selection Recommendation (Development Evidence Only)

1. **Primary Candidate Recommended for Final-Evaluation Planning:** **PatchCore (`ResNet18`, `384px`, `128`-D JL Coreset, post-crop `sigma = 4.0`)** clearly outperforms both Classical baselines and PaDiM across macro Image AUC (`0.9788` vs. `0.9313`/`0.9363`), macro Image AP (`0.9811` vs. `0.9270`/`0.9300`), macro `p95` Recall (`0.9125` vs. `0.6500`), Pixel AP (`0.4369` vs. `0.3215`/`0.3350`), AUPRO@0.30 (`0.9083` vs. `0.8668`/`0.8723`), and model state size (`19.7 MB` at `1%`).
2. **PaDiM Role:** Strong ultra-fast training (`~1s/category`) and inference (`~17 ms/img`) secondary baseline when spatial alignment is tight or compute/rebuild latency is constrained.
3. **Final Evaluation:** Exploratory `dev_validation` results (`20+20` per category) do not replace `final_test`. Await architecture review and approval before selecting final frozen configuration(s) and running the one-time locked `final_test` evaluation.

---

## 18. Comparison Reconciliation Addendum (Phase 2C.1)

- A formal comparison reconciliation, PaDiM regularization (`lambda = 0.001` vs. `0.01`) audit, normalized end-to-end vs. cached runtime comparison, multi-dimensional scorecard, and pre-registered `final_test` benchmark plan were completed in **[PHASE_2C_1_MODEL_SELECTION_RECONCILIATION.md](PHASE_2C_1_MODEL_SELECTION_RECONCILIATION.md)** (reconciled CSVs under `artifacts/experiment_runs/phase_2c_1_reconciliation/`).
- Historical Phase 2C tables above remain preserved intact; the reconciled tables include both `PaDiM 128-D (lambda = 0.001)` (`0.93625` Macro AUC) and `PaDiM 128-D (lambda = 0.01)` (`0.93125` Macro AUC) alongside `100-D` results.
