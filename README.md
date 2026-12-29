# CircuitSentry AI

[![CI](https://github.com/sanyog1215/CircuitSentry-AI/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/sanyog1215/CircuitSentry-AI/actions/workflows/tests.yml)

**Industrial PCB Visual Inspection, Pre-Inference Domain Validation & PatchCore Defect Localization**

CircuitSentry AI is an offline, human-in-the-loop industrial Printed Circuit Board (PCB) visual inspection and pixel-level defect localization system built on **frozen PatchCore (`1%` coreset)** with **ResNet18 (`IMAGENET1K_V1`)** multi-scale patch embeddings, an independent **CPU-only PCB input-suitability validator**, and an interactive **Glacier Blue Streamlit application**.

> **Human-in-the-Loop Research Prototype:** CircuitSentry AI is designed solely to support human visual inspection. It is **not** a certified manufacturing quality-control (QC) system and never issues automated pass/reject rulings. A `NO_ALERT_ABOVE_THRESHOLD` decision indicates an image score below the normal calibration threshold—it does not prove a PCB is defect-free.

---

## Problem Statement

Manual optical inspection of densely populated PCBs does not scale consistently, while classical rule-based Automated Optical Inspection (AOI) systems are brittle under subtle illumination or orientation shifts and require expensive per-defect-class pixel annotations. Furthermore, deploying raw one-class anomaly models in an interactive UI introduces a critical failure mode: arbitrary non-PCB uploads (such as application screenshots or documents) yield large out-of-distribution distances and trigger false `REVIEW` alerts.

CircuitSentry AI addresses both challenges through:
1. **Leakage-free normal-only anomaly modeling** trained independently per supported PCB category (`pcb1`–`pcb4`).
2. **An independent CPU-only `PCBInputValidator` gate** that blocks screenshots, documents, diagrams, blank/noisy frames, and mismatched categories before PatchCore ever runs.

---

## Product Demo

[![CircuitSentry AI Demo](docs/media/circuitsentry_ai_demo_poster.png)](docs/media/circuitsentry_ai_demo.mp4)

- **Format & Duration:** `90` seconds (`1920×1080`, `30 FPS`, H.264 MP4) with burned-in captions and optional [SRT subtitles](docs/media/circuitsentry_ai_demo.srt).
- **Walkthrough Summary:** Recorded live from the Glacier Blue Streamlit application (`circuitsentry_v1`), showing the Overview dashboard, explicit `pcb1` selection, normal `val_normal` inspection (`NO_ALERT_ABOVE_THRESHOLD`, `1.4984` vs `1.7169`), anomalous `dev_validation` inspection (`REVIEW`, `2.7266`, Inferno localization heatmap), pre-inference screenshot rejection (`UNSUPPORTED_CONTENT`), Model Intelligence architecture, and historical Phase 3 holdout benchmarks.
- **VisA Attribution:** Sample PCB imagery is from the VisA dataset (Zou et al., 2022, [arXiv:2207.14315](https://arxiv.org/abs/2207.14315)), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) (separate from the repository's MIT code license; see [docs/dataset/VISA_DATASET_CARD.md](docs/dataset/VISA_DATASET_CARD.md)).
- **Human-in-the-Loop Notice:** Research prototype only — not a certified manufacturing QC system; heatmaps are localization aids and `NO_ALERT_ABOVE_THRESHOLD` never certifies defect-free status.

---

## Application Preview (Glacier Blue UI)

| Overview Dashboard | Modern Drag-and-Drop Inspect Zone |
|---|---|
| ![Overview Dashboard](docs/assets/overview_dashboard.png) | ![Inspect Upload Zone](docs/assets/inspect_upload_zone.png) |

| Pre-Inference Screenshot Rejection (`UNSUPPORTED_CONTENT`) | Anomalous PCB Defect Localization (`REVIEW`) |
|---|---|
| ![Screenshot Rejection](docs/assets/screenshot_rejection_gate.png) | ![PCB Review Localization](docs/assets/pcb_review_localization.png) |

| Nominal PCB Within Threshold (`NO_ALERT_ABOVE_THRESHOLD`) | Model Intelligence Architecture |
|---|---|
| ![PCB Within Threshold](docs/assets/pcb_within_threshold.png) | ![Model Intelligence](docs/assets/model_intelligence.png) |

---

## Supported PCB Categories (VisA PCB1–PCB4)

Operator category selection is **explicitly required** (automatic category switching is disabled):

| Category | Physical Board | Background Fixture | Native Size | `train_core` Vectors (`1%` Coreset) | Frozen `val_normal p95` |
|---|---|---|---|---:|---:|
| `pcb1` | HC-SR04 Ultrasonic Sensor (Front) | Gray textured mat | `1404 x 1070` | `14,008 x 384` | `1.716931` |
| `pcb2` | HC-SR04 Ultrasonic Sensor (Back) | Gray textured mat | `1404 x 1070` | `13,972 x 384` | `1.684770` |
| `pcb3` | IR Obstacle Sensor | Bright green cutting mat | `1562 x 960` | `11,074 x 384` | `1.708812` |
| `pcb4` | TP4056 Micro-USB Charger | Dark black felt | `1358 x 1104` | `14,746 x 384` | `1.680559` |

---

## System Architecture

```mermaid
flowchart LR
    U["User Upload / Local Path"] --> TV["Technical Validation<br/>(Size, Format, Decode, RGB)"]
    TV --> IV["PCBInputValidator (CPU-Only)<br/>UI/Doc Cues · Occupancy · Quality · ResNet18 Prototypes"]
    IV -->|UNSUPPORTED_CONTENT / CATEGORY_MISMATCH / UNCERTAIN| BLK["Block Inference<br/>inspection_performed = False<br/>No Anomaly Score"]
    IV -->|QUALITY_WARNING| ACK["Operator Acknowledgement<br/>(Pixels Unaltered)"]
    IV -->|ACCEPTED| ENG["CircuitSentryEngine<br/>(Explicit Inspect PCB Click)"]
    ACK -->|Acknowledged| ENG
    ENG --> PRE["Aspect-Preserving Resize (384 px)<br/>Zero-Pad Mult-16 · ImageNet Norm"]
    PRE --> BB["Frozen ResNet18 (eval)<br/>layer2 + layer3 · 3x3 AvgPool -> 384-D"]
    BB --> NN["Isolated Category Memory Bank<br/>Chunked Exact L2 NN Search"]
    NN --> MAP["raw_max Score + Post-Crop<br/>Gaussian Smoothing (sigma = 4.0)"]
    MAP --> DEC["REVIEW (>= val_p95) or<br/>NO_ALERT_ABOVE_THRESHOLD + Inferno Heatmap"]
```

---

## Methodology

### 1. Frozen PatchCore (`1%`) & ResNet18 Pipeline
- **Backbone:** TorchVision `ResNet18` (`ResNet18_Weights.IMAGENET1K_V1`), frozen in `eval()` mode with gradients disabled.
- **Multi-Scale Local Patch Fusion:** Extracts `layer2` (128-D) and `layer3` (256-D), applies `AvgPool2d(kernel_size=3, stride=1, padding=1)`, bilinearly aligns spatial grids, and concatenates into `384`-D patch vectors.
- **Aspect-Preserving Geometry:** Resizes longest side to `384 px` (`INTER_AREA` / `INTER_LINEAR`) and zero-pads bottom/right to multiples of `16`, preserving component aspect ratios across `pcb1`–`pcb4`.
- **Category-Isolated Coreset Banks:** Fits `1%` greedy k-center coresets (`seed=42`, `128`-D Johnson–Lindenstrauss `SparseRandomProjection` used only for index selection while retaining full `384`-D `float32` vectors) strictly on normal `train_core` captures.
- **Scoring & Postprocessing:** Exact chunked L2 nearest-neighbor distance (`chunk_size=4096`), `raw_max` image-level score, unpadding prior to Gaussian smoothing (`sigma=4.0`) to eliminate padding-boundary artifacts, and `COLORMAP_INFERNO` / `COLORMAP_JET` rendering.

### 2. Independent PCB Input-Suitability Gate (`PCBInputValidator`)
Implemented separately from PatchCore in [`src/circuitsentry/inference/input_validation.py`](src/circuitsentry/inference/input_validation.py) (`CPU-only`, `0.0000 MB` GPU delta, `~89 ms` mean latency on decoded RGB):
- **Multi-Cue Evaluation:** Combines blank/uniform/static-noise detection, UI/document/diagram/collage indicators (`axis_aligned_edge_ratio`, `near_flat_gradient_ratio`, `exact_flat_ratio`, `long_line_score`), centered board-region occupancy (`center_edge_density`, 4x4 `center_active_blocks`), non-mutating image-quality checks, and `ResNet18` `avgpool` 512-D cosine similarity against `train_core` `0°`/`90°` prototypes.
- **Conservative Policies:** Rejects screenshots (including screenshots with embedded PCB thumbnails), documents, diagrams, blank frames, and non-PCB inputs (`UNSUPPORTED_CONTENT`) before `CircuitSentryEngine.inspect(...)` can be called; warns on mismatched board categories (`CATEGORY_MISMATCH`) without silently switching categories; gates `UNCERTAIN` inputs; and requires explicit operator acknowledgement on `QUALITY_WARNING`.

---

## Historical Phase 3 Benchmark Results (`final_test`)

> **Important Notice:** All metrics below are **historical benchmark measurements** evaluated once on the locked, leakage-free VisA custom clean `final_test` holdout (**`641` images**: `321` normal, `320` anomalous across `pcb1`–`pcb4`; `1` cross-split near-duplicate `pcb1/0187.JPG` excluded per [ADR-001](docs/decisions/ADR-001-EVALUATION-PROTOCOL.md)). They are not live runtime guarantees.

### Primary Selected Model (`patchcore_1pct`, Equal-Weight 4-Category Macro Mean)

| Metric | Value | Notes |
|---|---:|---|
| **Image Macro AUROC** | **`0.96706`** | `pcb1=0.97263`, `pcb2=0.94437`, `pcb3=0.95586`, `pcb4=0.99537` |
| **Pixel Macro AUROC** | **`0.98997`** | Full-image pixel localization |
| **AUPRO @ FPR<=0.30** | **`0.91875`** | Per-region overlap benchmark |
| **Final Evaluation Scope** | **`641` images** | `321` normal + `320` anomalous (`val_normal p95` operating point) |

### Comparative Phase 3 Model Summary (Macro Averages)

| Model | Image Macro AUROC | Image AP | `p95` F1 | Pixel Macro AUROC | AUPRO @ `0.30` | Mean Inference Latency |
|---|---:|---:|---:|---:|---:|---:|
| **`patchcore_1pct` (Selected)** | `0.96706` | **`0.96638`** | **`0.91081`** | `0.98997` | `0.91875` | `32.54 ms/img` |
| `patchcore_5pct` (Localization Alt.) | **`0.96753`** | `0.96547` | `0.90534` | **`0.99079`** | **`0.92414`** | `64.60 ms/img` |
| `padim_128d` (Secondary) | `0.90586` | `0.88554` | `0.77868` | `0.97561` | `0.88266` | `22.71 ms/img` |
| `classical_ct_hog_if` (Baseline) | `0.88639` | `0.88366` | `0.68232` | — | — | CPU baseline |

*(Full per-category confusion matrices, bootstrap CIs, and failure diagnostics are in [PHASE_3_FINAL_BENCHMARK.md](docs/reports/PHASE_3_FINAL_BENCHMARK.md).)*

---

## Technology Stack

- **Runtime & Language:** Python `3.12.10` (`win_amd64`)
- **Deep Learning & Vision:** PyTorch `2.16.0+cu132`, TorchVision `0.29.2+cu132`, OpenCV (`opencv-python-headless==5.1.0.95`), Pillow `13.0.0`, scikit-image `0.26.0`, scikit-learn `1.10.0`, NumPy `2.5.5`, SciPy `1.18.1`
- **Web Application:** Streamlit `1.69.0` (localhost-bound, telemetry disabled, zero external JS/CSS CDNs except optional Inter font fallback)
- **Testing & Reproducibility:** `pytest==9.2.0`, YAML/JSON frozen configs, SHA-256 release verification

---

## Repository Structure

```text
CircuitSentry_AI/
├── .streamlit/                 # Localhost server & Glacier Blue light theme config
├── app/                        # Streamlit UI entrypoint & modular Glacier Blue components
│   ├── assets/                 # Inline SVG brand emblem
│   └── components/             # Design tokens, CSS, navigation, validation, rendering, results
├── artifacts/
│   ├── experiment_runs/        # Lightweight benchmark JSON/CSV/MD summaries (heavy binaries ignored)
│   └── model_release/          # Local-only circuitsentry_v1 bundle (excluded from Git; rebuild locally)
├── configs/experiments/        # Frozen YAML experiment specifications (Phase 2A–Phase 3)
├── data/
│   ├── manifests/              # Immutable VisA PCB1–PCB4 manifest metadata (no raw images)
│   └── splits/                 # Official 1-class CSV & leakage-aware Phase 1C split CSVs
├── docs/
│   ├── assets/                 # Curated Glacier Blue application screenshots
│   ├── architecture/           # System architecture notes
│   ├── dataset/                # VisA Dataset Card, CC BY 4.0 license text, EDA contact sheets
│   ├── decisions/              # ADR-001 evaluation protocol
│   └── reports/                # Phase 0 through Phase 5A engineering & audit reports
├── requirements/               # Layered requirements & Windows py312 cu132 lockfile
├── scripts/                    # Dataset splitting, EDA, training/benchmarking, & v1.0.0 bundle packager
├── src/circuitsentry/          # Core Python package (data, preprocessing, features, detectors, inference)
└── tests/                      # Unit & integration tests (including AppTest & final_test guards)
```

---

## Windows Installation & Local Reproduction

### 1. Create Environment & Install Dependencies (Python 3.12, Windows 64-bit)

See [requirements/README.md](requirements/README.md) for the exact two-step CUDA-safe installation:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install "torch==2.16.0" --index-url https://download.pytorch.org/whl/cu132
.\.venv\Scripts\python.exe -m pip install -r requirements\vision-base.txt
.\.venv\Scripts\python.exe -m pip install -r requirements\app-ui.txt
.\.venv\Scripts\python.exe -m pip check
```

*(Note: Ensure `torchvision==0.29.2` compatible with `torch==2.16.0+cu132` is installed; or restore the exact full snapshot via `pip install -r requirements\windows-py312-cu132.lock.txt --extra-index-url https://download.pytorch.org/whl/cu132`.)*

### 2. Obtain VisA Dataset & Rebuild the `circuitsentry_v1` Model Bundle Locally

Raw VisA images and binary model release files (`~124 MB`: `ResNet18` ImageNet-1K `.pth` weights + `pcb1`–`pcb4` `.npz` memory banks) are **not** redistributed in this repository. To reproduce the exact `circuitsentry_v1` bundle locally:

1. Download the official Amazon Science VisA archive (`VisA_20220922.tar`, CC BY 4.0) from [amazon-science/spot-diff](https://github.com/amazon-science/spot-diff) and extract `pcb1`, `pcb2`, `pcb3`, and `pcb4` into `data/raw/visa/extracted/`.
2. Run the deterministic packager (builds `circuitsentry_v1` strictly from `train_core` & `val_normal` and verifies parity on `dev_validation`):

```powershell
.\.venv\Scripts\python.exe -B scripts\package_circuitsentry_v1.py
```

To verify SHA-256 checksums of an existing local bundle:

```powershell
.\.venv\Scripts\python.exe -B scripts\package_circuitsentry_v1.py --verify-only
```

### 3. Launch the Streamlit Application (`localhost:8501`)

```powershell
.\.venv\Scripts\python.exe -m streamlit run app\streamlit_app.py
```

---

## Testing

Run the full unit and integration test suite:

```powershell
.\.venv\Scripts\python.exe -B -m pytest tests\ -v
```

Tests that depend on the local `circuitsentry_v1` bundle or VisA raw images skip cleanly when those excluded local assets are not present, while all core engine, split-guard, classical/PaDiM/PatchCore unit, and synthetic Streamlit UI tests execute offline.

---

## Dataset, Pretrained Weight & License Notices

- **Original Source Code:** Licensed under the root **MIT License** ([LICENSE](LICENSE)) solely for original project-authored source code and documentation templates; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for explicit licensing boundaries.
- **Dataset:** Amazon Science **Visual Anomaly (VisA)** (`pcb1`–`pcb4`), licensed under **Creative Commons Attribution 4.0 International (CC BY 4.0)**. Full license text is preserved in [docs/dataset/LICENSE-DATASET](docs/dataset/LICENSE-DATASET) and metadata in [docs/dataset/VISA_DATASET_CARD.md](docs/dataset/VISA_DATASET_CARD.md). Raw images and masks are not included.
  > Zou, Y., Jeong, J., Pemula, L., Zhang, D., & Dabeer, O. (2022). *SPot-the-Difference Self-Supervised Pre-training for Anomaly Detection and Segmentation*. arXiv:2207.14315.
- **Backbone:** TorchVision `ResNet18_Weights.IMAGENET1K_V1` (`resnet18-f37072fd.pth`), not redistributed; fetched directly from official PyTorch repositories during local reproduction subject to applicable ImageNet and TorchVision terms.

---

## Known Limitations & Disclaimer

1. **Fixed Four-Category Scope:** Only supports VisA `pcb1`–`pcb4` under explicit operator selection; arbitrary third-party PCBs or heavily cluttered backgrounds may be blocked as `UNCERTAIN` or `UNSUPPORTED_CONTENT`.
2. **Fixture-Mat Sensitivity:** Because optional ROI cropping remains disabled (`roi_config=None`) to preserve the Phase 3 benchmark pipeline, dust or artifacts on surrounding workbench mats can raise full-image anomaly scores.
3. **Uncalibrated L2 Distances:** Reported anomaly scores are raw Euclidean patch distances, not calibrated defect probabilities.
4. **Input-Gate Scope:** `PCBInputValidator` is evaluated on permitted VisA development splits (`703` boards), `21` repository figures, and synthetic negative screenshots/documents; broad open-world photo rejection requires additional real-world negative data.
5. **Non-Certified Prototype:** Intended strictly for research, engineering portfolio review, and human-in-the-loop inspection assistance.

For the complete engineering trail, see [docs/README.md](docs/README.md).
