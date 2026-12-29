# Phase 2B2 — Four-Category PatchCore Engineering & Evaluation

**Project:** CircuitSentry AI  
**Date:** 2026-12-27  
**Configuration:** `configs/experiments/phase_2b2_patchcore_four_category.yaml` (`seed = 42`)  
**Runner Script:** `scripts/run_patchcore_four_categories.py`  
**Evaluation Scope:** Exploratory development evaluation across **`pcb1`**, **`pcb2`**, **`pcb3`**, and **`pcb4`** (`dev_validation` only: `20` normal + `20` anomalous images per category = `160` total dev images). **`final_test` was never accessed.** Historical Phase 2B1 PCB2 baseline results (`docs/reports/PHASE_2B1_PATCHCORE_PCB2.md`) and artifacts remain preserved and unmodified.

---

## 1. Experiment Design & Environment Preflight

- **Preflight Verification:**
  - `Python 3.12.10`, `torch 2.16.0+cu132`, `torchvision 0.29.2+cu132`, `CUDA 13.2`, `NVIDIA GeForce RTX 5060 Laptop GPU` (`7.96 GB` VRAM), `23.4 GB` total RAM (`8.9 GB` available at preflight), `327.71 GB` free disk space, `pip check` clean (`No broken requirements found.`), and lockfile diff showing only `torchvision==0.29.2+cu132` added since Phase 0B2.
- **Primary Architecture:** Independent category-specific **ResNet18** (`ResNet18_Weights.IMAGENET1K_V1`, frozen `0` trainable params, `.eval()`, `@torch.no_grad()`, `layer2 + layer3` with `AvgPool2d(3, stride=1, padding=1)`, `384`-D `float32`) at aspect-preserving **`384px` `max_side`** (`pad_multiple=16`), sequentially processed per category (`del` + `gc.collect()` + `torch.cuda.empty_cache()` between categories).
- **Split & Calibration Boundaries:** Memory banks built strictly from `train_core` (normal only); image (`p95`, `p97.5`, `p99`) and original-scale pixel (`p99`, `p99.5`) thresholds calibrated strictly from `val_normal`; evaluation on `dev_validation`; `final_test` guarded via `FinalTestAccessError`.

---

## 2. Per-Category Memory Banks (Independent Models, Sequential Execution)

No cross-category memory sharing was used. All selected bank vectors retain exact original `384`-D `float32` embeddings:

| Category | `train_core` / `val_normal` / `dev` | Native `(H×W)` | Resized `(H×W)` | Padded `(H×W)` | Grid `(H2×W2)` | Raw Vectors | `1%` Bank Vectors (MB) | `5%` Bank Vectors (MB) |
|---|---:|---|---|---|---|---:|---:|---:|
| `pcb1` | `768 / 136 / 40` | `1070×1404` | `293×384` | `304×384` | `38×48` | `1,400,832` | `14,008` (`20.520`) | `70,042` (`102.601`) |
| `pcb2` | `766 / 135 / 40` | `1070×1404` | `293×384` | `304×384` | `38×48` | `1,397,184` | `13,972` (`20.467`) | `69,859` (`102.333`) |
| `pcb3` | `769 / 136 / 40` | `960×1562` | `236×384` | `240×384` | `30×48` | `1,107,360` | `11,074` (`16.222`) | `55,368` (`81.105`) |
| `pcb4` | `768 / 136 / 40` | `1104×1358` | `312×384` | `320×384` | `40×48` | `1,474,560` | `14,746` (`21.601`) | `73,728` (`108.000`) |

---

## 3. Johnson–Lindenstrauss (JL) Projection Strategy & Benchmark

- **Implementation (`src/circuitsentry/anomaly_detection/patchcore.py`):** Deterministic `sklearn.random_projection.SparseRandomProjection(n_components=128, random_state=42)` applied chunked to reduce `384`-D search features to `128`-D **strictly during greedy k-center index selection**. Selected indices slice **original `384`-D** `train_core` vectors for memory-bank retention and `torch.cdist` inference (`exact_pytorch_cdist`).
- **Controlled `pcb1` Benchmark (`10,000` vectors, `5%` coreset = `500` centers):**
  - Runtime: `0.1651s` (unprojected `384`-D) vs. `0.1280s` (`128`-D JL projected, **`1.29×` faster** at 10k scale); **determinism verified (`idx1 == idx2`)**.
  - Index overlap vs. unprojected reference: `86 / 500` exact indices; full `384`-D space covering radius closely preserved (`mean` radius `1.20797 → 1.21069` `+0.23%`; `p95` `1.52915 → 1.53617` `+0.46%`; `max` `1.66055 → 1.76866`).
- **Full-Dataset Coreset Speedup (`pcb2` & All 4 Categories):**
  - Full `pcb2` `256px` `1%` (`637,312` vectors): `69.682s` (Phase 2B1 unprojected) vs. **`7.751s` (`9.0×` speedup)**.
  - Full `pcb2` `384px` `5%` (`1,397,184` vectors): `893.810s` (Phase 2B1 unprojected) vs. **`161.784s` (`5.52×` speedup)** while reducing peak GPU allocated VRAM (`4,109.29 MB → 2,801.44 MB`). Across all 4 categories, `1%` coreset builds averaged **`30.69s`** (`21.46–35.98s`) and `5%` averaged **`224.15s`** (`104.92–384.99s`).

---

## 4. Coreset Ratio Comparison (`1%` vs. `5%`, `raw_max` Scoring)

| Category | `1%` Img AUC | `5%` Img AUC | `1%` `p95` F1 (Rec / FPR) | `5%` `p95` F1 (Rec / FPR) | `1%` Pix AUC | `5%` Pix AUC | `1%` AUPRO@0.30 | `5%` AUPRO@0.30 |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| `pcb1` | 0.9600 | **0.9625** | `0.8947 (0.85 / 0.05)` | `0.8947 (0.85 / 0.05)` | 0.99805 | **0.99816** | 0.95124 | **0.95497** |
| `pcb2` | 0.9725 | **0.9750** | `0.9500 (0.95 / 0.05)` | `0.9500 (0.95 / 0.05)` | 0.96996 | **0.97635** | 0.86204 | **0.87979** |
| `pcb3` | **0.9825** | 0.9725 | **`0.8947 (0.85 / 0.05)`** | `0.8649 (0.80 / 0.05)` | 0.99450 | **0.99523** | 0.94603 | **0.95698** |
| `pcb4` | **1.0000** | **1.0000** | `0.9302 (1.00 / 0.15)` | `0.9302 (1.00 / 0.15)` | 0.97803 | **0.98196** | 0.83488 | **0.84145** |
| **Macro Avg** | **0.97875** | 0.97750 | **`0.91743 (0.913 / 0.075)`** | `0.90996 (0.900 / 0.075)` | 0.98514 | **0.98792** | 0.89855 | **0.90830** |

**Summary:** `1%` coreset (`~20 MB` bank/category, `~31s` build, `21.1 ms/img`) matches or slightly edges `5%` on macro image-level ranking (`0.9788` vs. `0.9775`), while `5%` (`~99 MB`, `~224s` build, `39.6 ms/img`) consistently improves pixel localization (`Pixel AUROC: 0.9851 → 0.9879`, `AUPRO@0.30: 0.8986 → 0.9083`) across every PCB category.

---

## 5. Canonical Neighborhood Reweighting Ablation (`b = 9`)

Comparing raw max patch distance (`raw_max`) against PatchCore's canonical `b=9` neighbor-density reweighting (`reweight_b9`, same memory banks and NN distances):

| Config (4-Cat Macro) | `raw_max` AUC / AP | `reweight_b9` AUC / AP | `raw_max` `p95` F1 (FPR) | `reweight_b9` `p95` F1 (FPR) | `raw_max` `p99` F1 | `reweight_b9` `p99` F1 |
|---|---:|---:|---|---|---|---|
| `384px`, `1%` Coreset | **0.97875** / 0.98058 | 0.97750 / **0.98063** | **`0.91743 (0.0750)`** | `0.90996 (0.0750)` | 0.87414 | 0.87414 |
| `384px`, `5%` Coreset | **0.97750** / **0.98107** | 0.97500 / 0.97904 | `0.90996 (0.0750)` | **`0.91605 (0.0625)`** | 0.88458 | **`0.89349`** |

Per-category effects were small and mixed: `reweight_b9` improved `pcb1 1%` (`0.9600 → 0.9650`), matched `pcb1 5%`, `pcb3 1%`, and `pcb4 1%/5%` identically, lowered `pcb2 5%` `p95 FPR` (`0.05 → 0.00`, reaching `0.97436` F1), and dipped slightly on `pcb2 1%` (`0.9725 → 0.9625`) and `pcb3 5%` (`0.9725 → 0.9650`).

---

## 6. Bounded `WideResNet50_2` Backbone Feasibility (`pcb2` Only)

- **Official Weights Verified:** `Wide_ResNet50_2_Weights.IMAGENET1K_V1` (`wide_resnet50_2-95faca4d.pth`, `138,223,492` bytes, SHA-256 `95faca4d11227dddf8633dbb5ff6c8a9003c1aa5b8945c73834b8007b10950b8`, `0` trainable params).
- **256px CUDA Smoke Test (`(2, 3, 256, 256)`):** `layer2=(2, 512, 32, 32)`, `layer3=(2, 1024, 16, 16)`, `embedding_dim=1536`, all outputs finite, `166.66 MB` peak allocated (`194.0 MB` reserved).
- **Controlled `pcb2` `256px` Comparison (`1%` JL Coreset, `sigma=4.0`, post-crop):**

| Backbone (`pcb2 256px 1%`) | Dim | Bank (MB) | Peak VRAM (MB) | Extract+Core+NN (s) | Img AUC (`raw_max`) | Img AP | `p95` F1 (Rec / FPR) | Pix AUC | Pix AP | AUPRO@0.30 |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|
| `ResNet18` | 384 | 9.335 | 817.6 | `14.11 + 7.75 + 0.42` | **0.9900** | **0.9903** | `0.8889 (0.80 / 0.00)` | **0.9736** | 0.0465 | 0.8362 |
| `WideResNet50_2` | 1536 | 37.342 | 1,149.4 | `18.12 + 8.31 + 0.96` | 0.9475 | 0.9624 | **`0.9000 (0.90 / 0.10)`** | 0.9682 | **0.0659** | **0.8418** |

- **384px `WideResNet50_2` Headroom Gate:** Explicitly triggered `SKIPPED_MEMORY_GUARD` before extraction because the unreduced `1,397,184 × 1,536` raw `float32` bank requires **`8,186.625 MB`** (`8.00 GB`), exceeding `70%` of available system RAM (`10,028.8 MB`) and exceeding `7.96 GB` GPU VRAM. Because `ResNet18` also outperformed `WideResNet50_2` on image AUROC (`0.9900` vs. `0.9475`) at `4×` lower memory, keeping `ResNet18` as the primary pipeline is well justified.

---

## 7. Localization Diagnostics (Post-Crop Smoothing Sweep, `384px`)

All smoothing runs cropped padding **before** `cv2.GaussianBlur` (`smooth_after_crop=True`), restored maps cleanly to each category's native `(H×W)`, and included all `20` normal all-zero masks alongside `20` anomalous masks per category:

| Category | Coreset | `sigma=0.0` (PixAUC / PixAP / AUPRO / `p99.5` Dice) | `sigma=2.0` (PixAUC / PixAP / AUPRO / `p99.5` Dice) | `sigma=4.0` (PixAUC / PixAP / AUPRO / `p99.5` Dice) |
|---|---|---|---|---|
| `pcb1` | `1%` | `0.9980 / 0.8727 / 0.9495 / 0.2999` | `0.9981 / 0.8748 / 0.9510 / 0.2956` | **`0.9981 / 0.8789 / 0.9512`** / `0.2859` |
| `pcb1` | `5%` | `0.9979 / 0.8747 / 0.9472 / 0.2914` | `0.9980 / 0.8762 / 0.9506 / 0.2868` | **`0.9982 / 0.8793 / 0.9550`** / `0.2789` |
| `pcb2` | `1%` | `0.9672` / **`0.0888`** / `0.8561 / 0.0735` | `0.9682 / 0.0881 / 0.8580 / 0.0727` | **`0.9700`** / `0.0860` / **`0.8620`** / `0.0709` |
| `pcb2` | `5%` | `0.9755` / **`0.0859`** / `0.8756 / 0.0760` | `0.9758 / 0.0852 / 0.8768 / 0.0755` | **`0.9764`** / `0.0836` / **`0.8798`** / `0.0742` |
| `pcb3` | `1%` | `0.9937` / **`0.3734`** / `0.9295 / 0.1300` | `0.9941 / 0.3731 / 0.9366 / 0.1280` | **`0.9945`** / `0.3682` / **`0.9460`** / `0.1240` |
| `pcb3` | `5%` | `0.9953 / 0.3643 / 0.9535 / 0.1325` | **`0.9953 / 0.3657`** / `0.9551 / 0.1312` | `0.9952 / 0.3632` / **`0.9570`** / `0.1285` |
| `pcb4` | `1%` | `0.9750 / 0.4164 / 0.8276 / 0.1873` | `0.9762` / **`0.4166`** / `0.8297 / 0.1832` | **`0.9780`** / `0.4145` / **`0.8349`** / `0.1767` |
| `pcb4` | `5%` | `0.9810` / **`0.4245`** / `0.8325 / 0.1733` | `0.9814 / 0.4240 / 0.8354 / 0.1716` | **`0.9820`** / `0.4208` / **`0.8415`** / `0.1672` |

`sigma = 4.0` consistently achieves the highest **AUPRO@0.30** across all 8 configurations, while `sigma = 0.0` retains slightly tighter `p99.5` Dice/IoU masks.

![Four-Category PatchCore Overlays](figures/phase_2b2/four_category_patchcore_overlays.png)

---

## 8. Image Metrics, 9. Pixel Metrics, 10. AUPRO & 11. Bootstrap Confidence Intervals (`raw_max`)

*All image CIs computed with `2,000` stratified bootstrap replicates resampling at the image unit (`20` normal + `20` anomalous per category). Pixel metrics and AUPRO (`FPR ≤ 0.30`) use `sigma = 4.0` post-crop across all `40` dev images per category.*

| Category (Coreset) | Img AUC `[95% CI]` | Img AP `[95% CI]` | `p95` Prec / Rec / F1 / FPR / FNR | `p95` CM (`[TN,FP;FN,TP]`) | `p99` F1 | Pix AUC / Pix AP | AUPRO@0.30 | `p99.5` Dice / IoU |
|---|---|---|---:|---|---:|---|---:|---|
| `pcb1 (1%)` | `0.9600 [0.895, 1.000]` | `0.9612 [0.902, 1.000]` | `0.944 / 0.850 / 0.895 / 0.050 / 0.150` | `[[19,1],[3,17]]` | 0.8000 | `0.9981 / 0.8789` | 0.9512 | `0.2859 / 0.1668` |
| `pcb1 (5%)` | `0.9625 [0.900, 0.998]` | `0.9657 [0.913, 0.998]` | `0.944 / 0.850 / 0.895 / 0.050 / 0.150` | `[[19,1],[3,17]]` | 0.7879 | `0.9982 / 0.8793` | 0.9550 | `0.2789 / 0.1620` |
| `pcb2 (1%)` | `0.9725 [0.910, 1.000]` | `0.9808 [0.941, 1.000]` | `0.950 / 0.950 / 0.950 / 0.050 / 0.050` | `[[19,1],[1,19]]` | 0.8889 | `0.9700 / 0.0860` | 0.8620 | `0.0709 / 0.0367` |
| `pcb2 (5%)` | `0.9750 [0.910, 1.000]` | `0.9833 [0.944, 1.000]` | `0.950 / 0.950 / 0.950 / 0.050 / 0.050` | `[[19,1],[1,19]]` | 0.9189 | `0.9764 / 0.0836` | 0.8798 | `0.0742 / 0.0385` |
| `pcb3 (1%)` | `0.9825 [0.933, 1.000]` | `0.9803 [0.930, 1.000]` | `0.944 / 0.850 / 0.895 / 0.050 / 0.150` | `[[19,1],[3,17]]` | 0.8333 | `0.9945 / 0.3682` | 0.9460 | `0.1240 / 0.0661` |
| `pcb3 (5%)` | `0.9725 [0.920, 1.000]` | `0.9752 [0.932, 1.000]` | `0.941 / 0.800 / 0.865 / 0.050 / 0.200` | `[[19,1],[4,16]]` | 0.8571 | `0.9952 / 0.3632` | 0.9570 | `0.1285 / 0.0686` |
| `pcb4 (1%)` | `1.0000 [1.000, 1.000]` | `1.0000 [1.000, 1.000]` | `0.870 / 1.000 / 0.930 / 0.150 / 0.000` | `[[17,3],[0,20]]` | 0.9744 | `0.9780 / 0.4145` | 0.8349 | `0.1767 / 0.0969` |
| `pcb4 (5%)` | `1.0000 [1.000, 1.000]` | `1.0000 [1.000, 1.000]` | `0.870 / 1.000 / 0.930 / 0.150 / 0.000` | `[[17,3],[0,20]]` | 0.9744 | `0.9820 / 0.4208` | 0.8415 | `0.1672 / 0.0913` |
| **Macro (`1%`)** | **0.9788** | **0.9806** | `0.927 / 0.913 / 0.917 / 0.075 / 0.088` | — | 0.8741 | `0.9851 / 0.4369` | 0.8986 | `0.1644 / 0.0916` |
| **Macro (`5%`)** | **0.9775** | **0.9811** | `0.926 / 0.900 / 0.910 / 0.075 / 0.100` | — | 0.8846 | **`0.9879`** / 0.4367 | **0.9083** | `0.1622 / 0.0901` |

*(Note: Anomaly scores are raw/reweighted Euclidean nearest-neighbor distances, not calibrated probabilities.)*

---

## 12. Runtime, GPU VRAM & Memory

- **Four-Category Suite Total Runtime:** `1,917.50s` (`~32.0 min`, including all `8` primary memory banks, `16` image evaluations, `24` full-resolution `1070×1404`/`960×1562`/`1104×1358` localization/AUPRO passes, and `16,000` bootstrap evaluations).
- **Peak GPU Allocated / Reserved VRAM:**
  - `1%` Coreset: `1,178.35–1,498.83 MB` allocated (`1,916–2,466 MB` reserved)
  - `5%` Coreset: `2,232.47–2,954.77 MB` allocated (`3,578–4,698 MB` reserved)
- **Peak Python `tracemalloc`:** `5,594.0 MB` (sequential category teardown prevented memory accumulation).
- **Per-Image Inference Latency (`dev_validation`):** `19.10–22.55 ms/img` (`1%`) and `34.10–42.20 ms/img` (`5%`).

---

## 13. Comparison with Phase 2A Classical Baselines (`dev_validation`)

| Category | Phase 2A Best Classical (`AUC` / `p95 Rec` / `p95 F1`) | Phase 2B2 PatchCore `1%` (`AUC` / `p95 Rec` / `p95 F1`) | Phase 2B2 PatchCore `5%` (`AUC` / `p95 Rec` / `p95 F1`) | Localization Added (Best AUPRO / PixAUC) |
|---|---|---|---|---|
| `pcb1` | `0.9650 / 0.650 / 0.7879` (`256px A IF`) | `0.9600 / 0.850 / 0.8947` (`RW9=0.9650`) | `0.9625 / 0.850 / 0.8947` | **0.9550 / 0.9982** (`PixAP=0.8793`) |
| `pcb2` | `0.9450 / 0.800 / 0.8421` (`256px B IF`) | `0.9725 / 0.950 / 0.9500` | **`0.9750 / 0.950 / 0.9500`** | **0.8798 / 0.9764** (`PixAP=0.0860`) |
| `pcb3` | `0.9100 / 0.350 / 0.5185` (`384px B IF`) | **`0.9825 / 0.850 / 0.8947`** | `0.9725 / 0.800 / 0.8649` | **0.9570 / 0.9952** (`PixAP=0.3682`) |
| `pcb4` | `0.9000 / 0.350 / 0.5000` (`256px B IF`) | **`1.0000 / 1.000 / 0.9302`** | **`1.0000 / 1.000 / 0.9302`** | **0.8415 / 0.9820** (`PixAP=0.4208`) |
| **Macro Avg** | `0.9300 / 0.538 / 0.6621` | **`0.9788 / 0.913 / 0.9174`** | `0.9775 / 0.900 / 0.9100` | **0.9083 / 0.9879** (`PixAP=0.4369`) |

PatchCore substantially outperforms all classical baselines across macro AUROC (`+0.0488`), macro `p95` recall (`+0.375`, eliminating the `pcb3`/`pcb4` false-negative collapse), and adds strong pixel-level defect localization.

![Four-Category PatchCore vs Classical](figures/phase_2b2/four_category_patchcore_vs_classical.png)

---

## 14. Limitations & 15. Recommendations for Phase 2C

### Limitations
1. Each `dev_validation` category contains `20` normal + `20` anomalous images (`95%` bootstrap CIs span `~4–10` AUROC points on `pcb1`–`pcb3`); these are exploratory development metrics only and cannot establish statistical significance or final benchmark numbers.
2. Unprojected `384px WideResNet50_2` exceeds single-shot `8 GB` VRAM / safe RAM budget without streaming batch projection.
3. All `24` unit & integration tests (covering Tasks 2–12) pass cleanly (`tests/`).

### Recommendations for Phase 2C
1. **Proceed to Phase 2C (`PaDiM` Baseline / Comparison)** using the exact same Phase 1C derived splits (`train_core`, `val_normal`, `dev_validation`, `final_test` locked) and the exact same evaluation metrics (`Img AUC`, `Img AP`, `Pix AUC`, `Pix AP`, **`AUPRO@0.30`**, `Dice`, `IoU`, stratified bootstrap CIs) for apples-to-apples comparison against Phase 2B2 PatchCore.
2. Based on Phase 2B2 evidence, **PatchCore (`ResNet18`, `384px`, `128`-D JL coreset, `sigma=4.0` post-crop)** is our clean primary baseline (`1%` for fast inference/high image F1, `5%` for strongest pixel AUPRO `0.9083`). Defer selecting the final `raw_max` vs. `reweight_b9` setting and production operating quantiles until multi-model development comparisons conclude (before touching `final_test`).
