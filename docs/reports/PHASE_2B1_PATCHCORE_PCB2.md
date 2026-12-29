# Phase 2B1 — PatchCore Compatibility & PCB2 Proof of Concept

**Project:** CircuitSentry AI  
**Date:** 2026-12-27  
**Configuration:** `configs/experiments/phase_2b1_patchcore_pcb2.yaml` (`seed = 42`)  
**Runner Script:** `scripts/run_patchcore_pilot.py`  
**Scope:** Single-category pilot on **`pcb2`** (`train_core`: 766 normal, `val_normal`: 135 normal, `dev_validation`: 20 normal + 20 anomalous; `final_test` strictly locked and never accessed)

---

## 1. Dependency Compatibility Findings

- **Pre-Phase-2B1 Baseline Snapshot:** Saved to `artifacts/experiment_runs/phase_2b1_patchcore_pcb2/pre_phase2b1_pip_freeze.txt` (`Python 3.12.10`, `torch==2.16.0+cu132`, `CUDA 13.2`, `NVIDIA GeForce RTX 5060 Laptop GPU` compute capability `(12, 0)`, `pip check` clean, lockfile diff `0`).
- **TorchVision Official Compatibility Check:**
  - Verified `https://download.pytorch.org/whl/cu132/torchvision/` (`HTTP 200 OK`) provides Windows `cp312` `win_amd64` wheels up to `torchvision==0.29.2+cu132`.
  - `pip install --dry-run --report - torchvision --index-url https://download.pytorch.org/whl/cu132` resolved **exactly 1 package change** (`torchvision==0.29.2+cu132`, requiring `torch >= 2.14.0`, `numpy`, `pillow != 8.3.*, >= 5.3.0`), proposing **zero changes** to `torch==2.16.0+cu132`, `cuda-*`, `nvidia-*`, `numpy==2.5.5`, or `pillow==13.0.0`.
- **Installation Outcome:** Installed `torchvision==0.29.2+cu132` cleanly; `python -m pip check` reports `No broken requirements found.` (`Anomalib`, `timm`, and `FAISS` were **not** installed).

---

## 2. Backbone Architecture & Pretrained Weights

- **Backbone:** `torchvision.models.resnet18` (`ResNet18FeatureExtractor` in `src/circuitsentry/feature_extraction/patchcore.py`)
- **Official Pretrained Weights:** `ResNet18_Weights.IMAGENET1K_V1`
  - **Source URL:** `https://download.pytorch.org/whl/...` / PyTorch Hub (`resnet18-f37072fd.pth`)
  - **File Size:** `46,830,571` bytes
  - **SHA-256:** `f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec`
- **Freezing & Inference Mode:** All backbone parameters frozen (`requires_grad = False`, `trainable params = 0`), `.eval()` mode enforced, `@torch.no_grad()` enabled, executed in `float32` on `cuda:0`.

---

## 3. Feature-Extraction Design

- **Intermediate Layers:** `layer2` (`128` channels, stride 8) and `layer3` (`256` channels, stride 16).
- **Local Neighborhood Aggregation:** `nn.AvgPool2d(kernel_size=3, stride=1, padding=1)` applied independently to `layer2` and `layer3` feature maps.
- **Spatial Alignment & Concatenation:** `layer3` bilinearly upsampled (`align_corners=False`) to `layer2` spatial resolution `(H2, W2)` and concatenated along channels, producing **`384`-dimensional** `float32` patch embeddings `(B * H2 * W2, 384)`.
- **Synthetic CUDA Verification:** Tested on `(2, 3, 256, 256)` synthetic CUDA tensor (`layer2: (2, 128, 32, 32)`, `layer3: (2, 256, 16, 16)`, all outputs finite on `cuda:0`) prior to PCB2 dataset runs.

---

## 4. Preprocessing Strategy (`pcb2` Native `1070×1404` H×W)

Implemented in `src/circuitsentry/preprocessing/patchcore.py`:
- **Resize Method:** Aspect-preserving resize (`cv2.INTER_AREA`) scaling the longer side (`1404px`) to `max_side ∈ {256, 384}` with no geometric distortion or aggressive center cropping.
- **Padding Method:** Minimal bottom/right zero-padding to the next multiple of `16` (`pad_multiple=16`) for clean `layer2`/`layer3` stride alignment; padding is cropped cleanly before upsampling anomaly maps back to `1070×1404`.
- **Normalization:** Official ImageNet channel normalization (`mean = [0.485, 0.456, 0.406]`, `std = [0.229, 0.224, 0.225]`) in `float32`.

| `max_side` | Resized `(H×W)` | Padded `(H×W)` | `layer2` Grid `(H2×W2)` | `layer3` Grid | Patches / Image |
|---:|---|---|---|---|---:|
| `256px` | `195×256` | `208×256` | `26×32` | `13×16` | **832** |
| `384px` | `293×384` | `304×384` | `38×48` | `19×24` | **1,824** |

---

## 5. Memory-Bank Construction & 6. Coreset Results

Memory banks were built strictly from `pcb2` `train_core` (`766` normal images) using deterministic greedy k-center selection (`seed = 42`, `float32`, `src/circuitsentry/anomaly_detection/patchcore.py`). Pre-allocation estimates matched actual allocations 100%:

| Run Tag | Raw Vectors | Raw Bank Est. (MB) | Coreset Ratio | Bank Vectors | Actual Bank (MB) | Coreset Time (s) |
|---|---:|---:|---:|---:|---:|---:|
| `256px_coreset1pct` | 637,312 | 933.562 | `1%` (`0.01`) | **6,373** | 9.335 | 69.682 |
| `256px_coreset5pct` | 637,312 | 933.562 | `5%` (`0.05`) | **31,866** | 46.679 | 95.974 |
| `384px_coreset1pct` | 1,397,184 | 2,046.656 | `1%` (`0.01`) | **13,972** | 20.467 | 87.694 |
| `384px_coreset5pct` | 1,397,184 | 2,046.656 | `5%` (`0.05`) | **69,859** | 102.333 | 893.810 |

---

## 7. Nearest-Neighbour Implementation

- Exact Euclidean nearest-neighbor matching implemented via chunked PyTorch `torch.cdist(query_chunk, bank, p=2.0)` (`nn_chunk_size = 4096`, `float32`, CUDA) — no FAISS used.
- Image-level anomaly score = maximum patch nearest-neighbor distance (`higher score = more anomalous`, not a calibrated probability).
- Spatial anomaly maps bilinearly upsampled to padded resolution, cropped to active `(H_res, W_res)`, smoothed with Gaussian blur (`sigma = 4.0`), and resized to `1070×1404` for pixel-level evaluation against in-memory binary masks (`raw_mask > 0`).

---

## 8. Image-Level Metrics (`pcb2` `dev_validation`, `20` Normal + `20` Anomalous)

*Thresholds (`p95`, `p97.5`, `p99`) calibrated exclusively on `pcb2` `val_normal` (`135` normal images).*

| Run Tag | Img AUC | Img AP | `p95` Prec / Rec / F1 / FPR / FNR | `p95` CM (`[TN,FP;FN,TP]`) | `p97.5` F1 (Rec / FPR) | `p99` F1 (Rec / FPR) |
|---|---:|---:|---|---|---|---|
| `256px_coreset1pct` | 0.9725 | 0.9783 | `1.000 / 0.850 / 0.919 / 0.000 / 0.150` | `[[20, 0], [3, 17]]` | 0.8571 (`0.75 / 0.00`) | 0.7500 (`0.60 / 0.00`) |
| `256px_coreset5pct` | 0.9650 | 0.9716 | `0.895 / 0.850 / 0.872 / 0.100 / 0.150` | `[[18, 2], [3, 17]]` | 0.8947 (`0.85 / 0.05`) | 0.7500 (`0.60 / 0.00`) |
| **`384px_coreset1pct`** | **0.9900** | **0.9917** | `0.905 / 0.950 / 0.927 / 0.100 / 0.050` | `[[18, 2], [1, 19]]` | 0.9500 (`0.95 / 0.05`) | **0.9744 (`0.95 / 0.00`)** |
| **`384px_coreset5pct`** | 0.9750 | 0.9833 | **`1.000 / 0.950 / 0.974 / 0.000 / 0.050`** | **`[[20, 0], [1, 19]]`** | **0.9744 (`0.95 / 0.00`)** | 0.9189 (`0.85 / 0.00`) |

---

## 9. Pixel-Level Localization Metrics (`pcb2` `dev_validation`)

| Run Tag | Pixel AUROC | Pixel AP | `val_p99` Pixel Thr | `val_p99` Dice | `val_p99` IoU | `val_p99.5` Pixel Thr | `val_p99.5` Dice | `val_p99.5` IoU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `256px_coreset1pct` | 0.9743 | 0.0402 | 1.3327 | 0.0482 | 0.0247 | 1.3545 | 0.0558 | 0.0287 |
| `256px_coreset5pct` | 0.9744 | 0.0418 | 1.2038 | 0.0487 | 0.0250 | 1.2291 | 0.0565 | 0.0291 |
| `384px_coreset1pct` | 0.9752 | 0.0851 | 1.4064 | 0.0604 | 0.0311 | 1.4326 | 0.0715 | 0.0371 |
| **`384px_coreset5pct`** | **0.9773** | **0.0851** | 1.2851 | 0.0604 | 0.0312 | 1.3195 | **0.0719** | **0.0373** |

- **Interpretation of High Pixel AUROC vs. Low Pixel AP / Dice / IoU:**
  - `Pixel AUROC` (`0.974–0.977`) confirms anomaly maps rank defective pixels sharply above normal pixels (visually verified in `pcb2_patchcore_overlays.png`).
  - However, `pcb2` defects average only `~0.41%` (`0.27%` median) of image pixels. At `val_normal p99.5` (`0.5%` background false-positive rate across all 40 images) and with `sigma = 4.0` Gaussian blur on a `38×48` (`8×8 px` stride) grid, diffuse anomaly halos produce far more false-positive boundary pixels than true foreground pixels, depressing `Pixel AP`, `Dice`, and `IoU`.

---

## 10. Comparison with Phase 2A Classical PCB2 Baseline

| Model (`pcb2` `dev_validation`) | Img AUC | Img AP | `p95` Recall | `p95` FPR | `p95` F1 | Pixel AUROC |
|---|---:|---:|---:|---:|---:|---:|
| Classical Weakest (`256px Config A IF`) | 0.7425 | 0.7156 | 0.60 | 0.15 | 0.6857 | N/A |
| Classical Best (`256px Config B CT+HOG IF`) | 0.9450 | 0.9563 | 0.80 | 0.10 | 0.8421 | N/A |
| **PatchCore `384px_coreset1pct` (ResNet18)** | **0.9900** | **0.9917** | **0.95** | 0.10 (`0.00` at `p99`) | **0.9268** (`0.9744` at `p99`) | **0.9752** |
| **PatchCore `384px_coreset5pct` (ResNet18)** | 0.9750 | 0.9833 | **0.95** | **0.00** | **0.9744** | **0.9773** |

PatchCore substantially improves image-level ranking (`+0.045` AUROC over best classical), raises `p95` recall (`0.80 → 0.95`) while achieving `0.00` FPR (`384px 5%`), and adds strong spatial localization (`0.9773` Pixel AUROC).

![PatchCore PCB2 Overlays](figures/phase_2b1/pcb2_patchcore_overlays.png)
![PatchCore vs Classical PCB2](figures/phase_2b1/pcb2_patchcore_vs_classical.png)

---

## 11. GPU / RAM Consumption & 12. Runtime

- **Device:** `NVIDIA GeForce RTX 5060 Laptop GPU` (`8,151 MiB` total VRAM)
- **Peak GPU Allocated / Reserved Memory:**
  - `256px` runs: `1,881.08 MB` allocated (`2,130.0 MB` / `1,894.0 MB` reserved)
  - `384px` runs: `4,109.29 MB` allocated (`4,736.0 MB` / `4,124.0 MB` reserved)
- **Peak Python `tracemalloc`:** `3,985.33 MB`
- **Timings:**
  - Total end-to-end pilot runtime (`4` configurations): `1,379.47s` (`~23.0 min`)
  - Feature extraction (`train_core` + `val_normal` + `dev_validation`): `15.75s` at `256px`, `14.42s` at `384px`
  - Coreset selection: `69.68s` (`256px 1%`), `95.97s` (`256px 5%`), `87.69s` (`384px 1%`), **`893.81s` (`384px 5%`, 69,859 sequential GPU loop iterations)**
  - Nearest-neighbor search (`dev_validation`, `40` images): `0.055s` (`256px 1%`), `0.251s` (`256px 5%`), `0.229s` (`384px 1%`), `0.886s` (`384px 5%`)
  - Total `dev_validation` per-image inference latency (feature extract + NN + map blur): `19.30–37.85 ms/image` (`~26–52 FPS`)

---

## 13. Failure Cases

- **Hardest Anomaly (`056.JPG`, `missing`):** Scored `1.594` vs. `val_p95 = 1.651` in `384px 1%` (`1.426` vs `1.589` in `384px 5%`). As shown in row 3 of `pcb2_patchcore_overlays.png`, the missing SMD resistor is tiny relative to the `38×48` (`8×8 px` stride) ResNet18 `layer2` grid, so its patch distance barely fell short of normal background maxima.
- **Normal False Positives (`384px 1%` at `p95`):** `0400.JPG` (`1.667`) and `0621.JPG` (`1.688`) exceeded `val_p95 = 1.651` (row 4 of `pcb2_patchcore_overlays.png` shows mild response over textured board/IC silkscreen). Both cleared cleanly at `p99` (`1.761`) and under `384px 5%` (`0.00` FPR at `p95`).

---

## 14. Deviations from Canonical PatchCore (Explicitly Documented)

1. **Backbone:** Used frozen `ResNet18` instead of `WideResNet-50-2` as a conservative pilot backbone.
2. **Preprocessing:** Used aspect-preserving resize + minimal mod-16 zero-padding (`195×256 → 208×256`, `293×384 → 304×384`) instead of square center-cropping to preserve PCB pin headers.
3. **Coreset Selection:** Ran greedy k-center directly in full `384`-dimensional `float32` space without Johnson–Lindenstrauss sparse random projection (explaining the `893.8s` `384px 5%` build time).
4. **Nearest-Neighbor Engine:** Used exact chunked PyTorch `torch.cdist` instead of FAISS approximate/exact index.
5. **Image-Level Scoring:** Used raw maximum patch distance without canonical neighbor density re-weighting (`1 - exp(...)` over `b`-nearest bank neighbors).

---

## 15. Limitations & Recommended Next Experiments

1. **Small Development Sample (`20+20`):** `1` image = `5%` recall/FPR step; do not over-generalize single-image margins before multi-category evaluation.
2. **Coreset Build Latency at `384px 5%`:** `893.8s` per category would take `~60 min` across 4 categories without sparse random projection (`SparseRandomProjection` to ~128 dims for k-center distance estimation, as in canonical PatchCore) or preferring `1%` coreset (`87.7s`, `ImgAUC = 0.9900`).
3. **Localization Metric Enrichment:** Add **AUPRO** (and optionally test tighter `sigma` or `WideResNet-50-2` comparison) before locking final configuration.
4. **Next Step (Pending Approval):** Expand PatchCore evaluation to `pcb1`, `pcb3`, and `pcb4` (`dev_validation` only; `final_test` remains locked).

---

## 16. Technical Audit Addendum (Phase 2B1.1)

- A comprehensive technical audit, canonical PatchCore compliance review, localization smoothing diagnostic (`AUPRO`, `sigma = 0.0` to `4.0`), `2,000`-replicate stratified bootstrap CI analysis, and reproducibility verification were completed in **[PHASE_2B1_1_PATCHCORE_TECHNICAL_AUDIT.md](PHASE_2B1_1_PATCHCORE_TECHNICAL_AUDIT.md)**.
- **Audit Conclusion:** All historical Phase 2B1 metrics and configurations above remain verified and unaltered (zero code defects requiring metric corrections); additional determinism/calibration tests were added to `tests/unit/test_patchcore_components.py` (`19 passed` across the test suite).
