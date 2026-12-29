# PHASE 4A — MODEL PACKAGING & PRODUCTION-STYLE INFERENCE ENGINE

**Project:** CircuitSentry AI  
**Release Bundle:** `artifacts/model_release/circuitsentry_v1/` (`circuitsentry_patchcore_1pct`, `v1.0.0`)  
**Inference Engine:** `src/circuitsentry/inference/engine.py` (`CircuitSentryEngine`)  
**Packager Script:** `scripts/package_circuitsentry_v1.py`  
**Verification Summary:** `artifacts/experiment_runs/phase_4a_packaging/packaging_verification.json`  
**Status:** Complete — Frozen PatchCore 1% packaged cleanly across `pcb1`–`pcb4`; awaiting Phase 4B approval before UI integration

---

## 1. Release Bundle Structure (`circuitsentry_v1`)

Phase 3 persisted fitted model metadata, calibration thresholds, and benchmark outputs rather than serialized PatchCore 1% memory-bank `.npz` arrays. Therefore, `scripts/package_circuitsentry_v1.py` deterministically rebuilt the exact Phase 3 PatchCore 1% memory banks from normal `train_core` images (`seed = 42`) and verified exact `0.000000` score and threshold parity against Phase 3 before exporting `artifacts/model_release/circuitsentry_v1/`:

```text
artifacts/model_release/circuitsentry_v1/
├── manifest.json
├── README.md
├── backbone/
│   └── resnet18_imagenet1k_v1.pth
├── categories/
│   ├── pcb1/
│   │   ├── memory_bank.npz
│   │   ├── calibration.json
│   │   └── metadata.json
│   ├── pcb2/
│   │   ├── memory_bank.npz
│   │   ├── calibration.json
│   │   └── metadata.json
│   ├── pcb3/
│   │   ├── memory_bank.npz
│   │   ├── calibration.json
│   │   └── metadata.json
│   └── pcb4/
│       ├── memory_bank.npz
│       ├── calibration.json
│       └── metadata.json
├── configs/
│   └── inference.yaml
└── checksums/
    └── SHA256SUMS
```

- **Bundle Footprint:** `16` verified release files totaling **`123.896 MB`**.
- **Storage Format Safety:** Memory banks are stored in NumPy `.npz` archives (`allow_pickle=False` enforced on load; no arbitrary pickled Python objects). Backbone weights are loaded offline via `torch.load(..., map_location="cpu", weights_only=True)` after cryptographic SHA-256 verification.
- **Data Protection:** No raw VisA training, validation, or test images are included in the release bundle, and `final_test` was never accessed during Phase 4A.
- **Attribution:** Amazon Science VisA dataset (`pcb1`–`pcb4`, `CC BY 4.0` / Attribution 4.0 International) and official TorchVision `ResNet18_Weights.IMAGENET1K_V1`.

---

## 2. Frozen Model Configuration (`configs/inference.yaml`)

- **Model Identity:** `circuitsentry_patchcore_1pct`, version `1.0.0` (schema `1.0.0`)
- **Supported Categories (Explicit Selection Required):** `pcb1`, `pcb2`, `pcb3`, `pcb4` (automatic category classification intentionally disabled)
- **Backbone:** Frozen `ResNet18` (`IMAGENET1K_V1`), `layer2 + layer3`, `AvgPool2d(kernel_size=3, stride=1, padding=1)`, `384`-D concatenated embeddings
- **Preprocessing:** Aspect-preserving resize (`resolution_max_side=384`, `INTER_AREA` downsample / `INTER_LINEAR` upsample), bottom/right zero-padding to `pad_multiple=16`, ImageNet normalization (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`)
- **Memory-Bank Coreset:** `coreset_ratio=0.01`, `seed=42`, `SparseRandomProjection` (`128`-D used strictly for greedy k-center index selection), retaining full **`384`-D `float32`** nearest-neighbor vectors
- **Inference & Postprocessing:** Exact chunked L2 nearest-neighbor search (`nn_chunk_size=4096`), `raw_max` image anomaly score (`reweighting_enabled=false`), bilinear upsampling to `padded_hw`, padding crop prior to Gaussian smoothing (`gaussian_sigma=4.0`), bilinear resize to exact original `(height, width)`
- **Decision Policy:** `REVIEW` when `anomaly_score >= image_threshold` (`val_normal p95`); `NO_ALERT_ABOVE_THRESHOLD` otherwise (never auto-reject; never described as proof a PCB is defect-free)
- **ROI Extension Hook (`ROIConfig`):** Disabled by default (`enabled=false`); preserves full raw diagnostic map (`raw_anomaly_map`) and emits a validation warning if enabled

---

## 3. Release File Checksums (`checksums/SHA256SUMS`)

All `16` files inside `circuitsentry_v1` are verified at startup and category load time by `CircuitSentryEngine(..., verify_checksums=True)`:

| Bundle File | SHA-256 Digest |
|---|---|
| `manifest.json` | `c3168bc1a4583886821de335527939a81ccf5d315860ed65e9e08da6468f767e` |
| `README.md` | `5b1956a69e05bd75f6ee5fb54b27b1392391bc08074427eb10e545192419d637` |
| `configs/inference.yaml` | `7ae8406cb6803e4c585f74485e7e6982ec71bc7b4086ae922d247351ea092dfa` |
| `backbone/resnet18_imagenet1k_v1.pth` | `f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec` |
| `categories/pcb1/memory_bank.npz` | `33c792d2c3b4e6e2aca4f5a82da51839e8e39d7737143e6f99b032f7369572fd` |
| `categories/pcb1/calibration.json` | `6cb4e8de3305cb169381049955033ffff107b788cb92e38d9edd48ed8b5fed68` |
| `categories/pcb1/metadata.json` | `6e8d821dd7ccdb68c06aee202eb5b7c68c4dbfc10095d3d901fa7bd82d13dcfb` |
| `categories/pcb2/memory_bank.npz` | `ad3f985850d7b37d61201b5fc651ff266a31968c1d015052dee961401192a482` |
| `categories/pcb2/calibration.json` | `2a3aae1d52e163423179eaa4c966d49df1abb92da0dca1e8c9252a8c0ae29b47` |
| `categories/pcb2/metadata.json` | `c0f7bf1e941fdd10c975446450de40c3a9ab6ac1df636957eaefc97ff9847a06` |
| `categories/pcb3/memory_bank.npz` | `79cff7b15d35a99681031b7087de2d4d79b34e6d319dc96c4fa9cec52c2aa95e` |
| `categories/pcb3/calibration.json` | `b9f0f28b460b9a6a4a4b2b6ad1e7a1e407c8a9901ea274f696926def657bc01e` |
| `categories/pcb3/metadata.json` | `fb44ceb6389162ee9533b6a24b07a3d07ac0e7e5a42766bb635d2014b2d5994b` |
| `categories/pcb4/memory_bank.npz` | `b7b5ca19aae5a4968184c58ee7b2355ca5ad113433a017322b09da7d1919b149` |
| `categories/pcb4/calibration.json` | `8fc508e6abb599508d16b7d4c1e7b9a86b6b02e76d58347550b31cbc81b8ef09` |
| `categories/pcb4/metadata.json` | `5ab1966f74fde6dea0cd304692edd44bf32524a05b96c1b0afdc48182e090d29` |

- **Phase 3 Reference Config SHA-256 (`phase_3_final_benchmark.yaml`):** `a9194bf60ad0f84b49b336f6115a557ca4d5833a244501e61c922877b1616433`

---

## 4. Backbone Weights

- **Artifact:** `backbone/resnet18_imagenet1k_v1.pth` (`46,830,571` bytes)
- **Official Source:** `torchvision.models.ResNet18_Weights.IMAGENET1K_V1` (`https://download.pytorch.org/models/resnet18-f37072fd.pth`)
- **Integrity:** Matches the verified Phase 3 cached weight hash (`f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec`) byte-for-byte. Zero network requests occur at engine startup or inference time.

---

## 5. Category Memory-Bank Dimensions

Every category memory bank was rebuilt deterministically from `train_core` normal images only and matches Phase 3 `model_state_metadata.json` vector counts identically:

| Category | `train_core` Images | Source Raw Patches | Retained Bank Shape | Dtype | Uncompressed RAM (`MB`) | `.npz` Size (Bytes) | Feature Grid | Resized -> Padded | Source `H x W` |
|---|---:|---:|---|---|---:|---:|---|---|---|
| `pcb1` | `768` | `1,400,832` | `(14008, 384)` | `float32` | `20.520` | `21,628,890` | `38 x 48` | `293 x 384` -> `304 x 384` | `1070 x 1404` |
| `pcb2` | `766` | `1,397,184` | `(13972, 384)` | `float32` | `20.467` | `21,573,306` | `38 x 48` | `293 x 384` -> `304 x 384` | `1070 x 1404` |
| `pcb3` | `769` | `1,107,360` | `(11074, 384)` | `float32` | `16.222` | `17,098,794` | `30 x 48` | `236 x 384` -> `240 x 384` | `960 x 1562` |
| `pcb4` | `768` | `1,474,560` | `(14746, 384)` | `float32` | `21.601` | `22,768,362` | `40 x 48` | `312 x 384` -> `320 x 384` | `1104 x 1358` |
| **Total** | **`3,071`** | **`5,379,936`** | **`53,800` vectors** | `float32` | **`78.810`** | **`83,069,352`** | — | — | — |

---

## 6. Calibration Thresholds (`val_normal` Only)

Exact match (`<= 1e-6`) to Phase 3 `val_normal_calibration_thresholds.json`:

| Category | Calibration Images (`val_normal`) | Image Primary `p95` | Image `p97.5` | Image `p99` | Pixel `p99` | Pixel Primary `p99.5` |
|---|---:|---:|---:|---:|---:|---:|
| `pcb1` | `135` | `1.716931` | `1.794114` | `1.901532` | `1.381541` | `1.411699` |
| `pcb2` | `135` | `1.684770` | `1.733625` | `1.780057` | `1.403588` | `1.433101` |
| `pcb3` | `136` | `1.708812` | `1.737317` | `1.850766` | `1.406397` | `1.442089` |
| `pcb4` | `136` | `1.680559` | `1.735577` | `2.052013` | `1.437859` | `1.477005` |

---

## 7. Runtime & Dependency Versions

- **Python:** `3.12.10`
- **Core Packages:** `torch==2.16.0+cu132`, `torchvision==0.29.2+cu132`, `numpy==2.5.5`, `scipy==1.18.1`, `pandas==3.1.2`, `scikit-learn==1.10.0`, `opencv-python-headless==5.1.0.95`, `pillow==13.0.0`, `scikit-image==0.26.0`, `pyyaml==6.0.5`.

---

## 8. Inference Result Contract & Input Validation

### `InspectionResult` Dataclass (`src/circuitsentry/inference/engine.py`)
- `category: str` (`pcb1`..`pcb4`)
- `model_name: str` (`circuitsentry_patchcore_1pct`), `model_version: str` (`1.0.0`)
- `anomaly_score: float` (`raw_max` L2 distance; uncalibrated, not a probability)
- `image_threshold: float` (frozen category `val_normal p95`)
- `requires_review: bool` (`anomaly_score >= image_threshold`)
- `decision: str` (`"REVIEW"` or `"NO_ALERT_ABOVE_THRESHOLD"`)
- `original_width: int`, `original_height: int`
- `inference_latency_ms: float`
- `anomaly_map: np.ndarray` (`float32`, shape `(original_height, original_width)`)
- `anomaly_overlay: np.ndarray` (`uint8` RGB blended JET heatmap, shape `(original_height, original_width, 3)`)
- `warnings: tuple[str, ...]`
- `pixel_threshold: float` (frozen category `val_normal p99.5`)
- `roi_applied: bool`, `raw_anomaly_map: np.ndarray | None`

### Input Validation & Non-Blocking Quality Warnings
- **Hard Rejections (`InvalidInputError` / `UnsupportedCategoryError`):** Empty/`None` inputs, corrupt/unreadable byte streams, unsupported image formats (only JPEG/PNG/BMP/TIFF/WEBP allowed when format metadata exists), dimensions `< 64 px`, invalid dimensionality or unexpected channel counts (anything other than 2D grayscale, 3-channel RGB, or 4-channel RGBA), `NaN`/`Inf` floats, unsupported dtypes, and missing/unknown categories.
- **Non-Blocking Quality Warnings:** Emitted without modifying input pixels for small resolution (`<256` min side or `<384` max side), low edge sharpness (`Laplacian variance < 15.0`), extreme dark exposure (`mean luma < 15.0` or `>85% <= 5`), extreme bright exposure (`mean luma > 240.0` or `>85% >= 250`), color-mode normalization (`L`/`RGBA -> RGB`), and active `ROIConfig(enabled=True)`.

---

## 9. Verification Results

### Packaged Bundle Dev-Set Parity (`dev_validation`, `160` Images — Zero `final_test` Access)

1. **Batch-Build (`B=16`) vs Phase 2B2/Phase 3:** `max_abs_diff = 0.000000` across all `4` categories.
2. **Live Single-Image (`B=1`) `CircuitSentryEngine.inspect(...)` vs Phase 2B2 Reference (`160` Images):**

| Category | Dev Images | Batch `B=16` Max Diff | Single-Image `B=1` Max Diff | Decision Mismatches | Mean `B=1` Latency (ms/img) | `p95` Latency (ms/img) |
|---|---:|---:|---:|---:|---:|---:|
| `pcb1` | `40` | `0.000000` | `0.000748` | `0 / 40` | `22.107` | `14.843` |
| `pcb2` | `40` | `0.000000` | `0.000405` | `0 / 40` | `14.907` | `17.394` |
| `pcb3` | `40` | `0.000000` | `0.000518` | `0 / 40` | `15.803` | `17.214` |
| `pcb4` | `40` | `0.000000` | `0.000622` | `0 / 40` | `18.304` | `21.145` |

*(The sub-millievent `0.0004–0.00075` delta between `B=1` single-image execution and `B=16` batched extraction matches standard cuDNN `B=1` vs `B=16` float32 convolution kernel rounding with `0 / 160` decision flips.)*

### Automated Test Suite
- `pytest tests/ -v`: **`33 passed in 11.02s`** (`0` failed, `0` skipped):
  - `tests/unit/test_inference_engine.py`: Manifest validation, SHA-256 tamper rejection, bank dimension guards, independent category loading, invalid/corrupt input errors, blur/exposure/small warnings, `REVIEW` vs `NO_ALERT_ABOVE_THRESHOLD` decision contract, `ROIConfig` hook, CPU/CUDA parity, and determinism.
  - `tests/integration/test_release_bundle.py`: Live `circuitsentry_v1` checksums, category isolation, Phase 3 calibration parity, 16-image `dev_validation` end-to-end parity, original shape preservation, and `FinalTestAccessError` retention.

---

## 10. Hardware Resource Usage (RTX 5060 Laptop GPU, 8 GB VRAM)

- **GPU Memory After Preloading Backbone + All 4 Category Banks (`pcb1`–`pcb4`):** **`89.85 MB`** allocated.
- **Peak GPU Allocated During `inspect()` Inference:** **`257.52 MB`** (`396.00 MB` reserved).
- **Overall Mean Single-Image Inference Latency:** **`17.78 ms/image`** (`~56.2 FPS`).
- **Disk Footprint:** **`123.896 MB`** complete release bundle.

---

## 11. Known Limitations

1. **Manual Category Selection:** Operators/UI must explicitly specify `pcb1`, `pcb2`, `pcb3`, or `pcb4`; submitting a board under the wrong category will score every patch as anomalous.
2. **Background Scuffs / Dust Sensitivity:** As observed in Phase 3, artifacts on surrounding fixture mats can exceed `val_normal p95` when the optional `ROIConfig` is disabled (the validated default).
3. **Custom ROI Pipeline Unvalidated:** Enabling `ROIConfig` masks the anomaly map outside the board ROI, which alters score distributions and invalidates Phase 3 `val_normal p95` thresholds until re-calibrated and validated.
4. **No Warranty of Zero Defects on `NO_ALERT_ABOVE_THRESHOLD`:** Scores below `val_normal p95` indicate absence of a detected distance outlier above the threshold, not proof that subtle micro-defects do not exist (`Phase 3` FNR `7.81%`).

---

## 12. Reproduction Instructions

To rebuild the release bundle deterministically from frozen `train_core` / `val_normal` splits and verify all `16` checksums plus `160`-image `dev_validation` parity:

```powershell
.\.venv\Scripts\python.exe -B scripts\package_circuitsentry_v1.py
```

To verify existing release checksums and `dev_validation` parity without rebuilding the `.npz` banks:

```powershell
.\.venv\Scripts\python.exe -B scripts\package_circuitsentry_v1.py --verify-only
```

To run the complete unit + integration test suite:

```powershell
.\.venv\Scripts\python.exe -B -m pytest tests\ -v
```
