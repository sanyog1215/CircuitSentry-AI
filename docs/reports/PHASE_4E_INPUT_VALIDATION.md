# Phase 4E — PCB Input Intelligence, Domain Validation & Glacier Blue Dark Theme Correction

**Project:** CircuitSentry AI  
**Scope:** Independent pre-inference PCB suitability validation (`src/circuitsentry/inference/input_validation.py`), Streamlit workflow gating (`app/`), and Glacier Blue dark-theme restoration (`.streamlit/config.toml`, `app/components/`)  
**Frozen Model Release:** `artifacts/model_release/circuitsentry_v1/` (`circuitsentry_patchcore_1pct`, `v1.0.0` — 16/16 SHA-256 checksums unchanged)  
**Status:** Complete — All 48 unit/integration tests pass; live HTTP health verified; waiting for manual browser visual sign-off and ChatGPT architecture review before GitHub publication

---

## 1. Root Cause of Arbitrary Screenshot Acceptance

Inspection of `app/components/validation.py`, `app/streamlit_app.py`, and `src/circuitsentry/inference/engine.py` confirmed why a CircuitSentry UI screenshot was accepted and scored by PatchCore:

1. **Technical-Only Upload Validation (`app/components/validation.py :: validate_uploaded_bytes`):**
   - Verified only byte emptiness, 25 MB max size, file extension (`jpg`, `jpeg`, `png`, `bmp`, `tif`, `tiff`, `webp`), PIL decode/verify, minimum `64 x 64` px geometry, and RGB conversion (`CircuitSentryEngine._validate_and_to_rgb_uint8`).
   - Any valid PNG/JPEG screenshot (such as a `1280 x 720` or `1536 x 960` application capture) passed every technical check.
2. **Unconditional Inference Execution (`app/streamlit_app.py` -> `CircuitSentryEngine.inspect(...)`):**
   - Clicking **Inspect PCB** immediately called `engine.inspect(validated_upload.raw_bytes, category=selected_cat, roi_config=None)`.
   - PatchCore (`ResNet18 layer2+layer3` 384-D nearest-neighbor distance against normal PCB memory banks) has no out-of-domain rejection gate: out-of-distribution screenshots yield high patch distances relative to `val_normal p95` and therefore produce a **`REVIEW`** decision and heatmap instead of being rejected.
3. **Glacier Blue Light-Theme Regression:**
   - `.streamlit/config.toml` had been set to `base = "light"`, `backgroundColor = "#EAF6FF"`, `secondaryBackgroundColor = "#DCEEFF"`, `textColor = "#0A1F44"`, and `app/components/design_tokens.py` + `app/components/styles.py` styled `.stApp` with `#EAF6FF` and cards with `#FFFFFF`, creating a dark `#0A1F44` sidebar next to a pale main canvas and white cards.

---

## 2. Input-Validation Architecture

Implemented an independent, CPU-only validation gate completely outside PatchCore:

- **Module:** `src/circuitsentry/inference/input_validation.py` (exported in `src/circuitsentry/inference/__init__.py`)
- **Profile Builder:** `scripts/build_input_validation_profiles.py` -> `src/circuitsentry/inference/pcb_domain_profiles.json` (`82,170` bytes, generated strictly from `train_core` normal captures: `768` `pcb1`, `766` `pcb2`, `769` `pcb3`, `768` `pcb4` = `3,071` images; zero `val_normal`, `dev_validation`, or `final_test` access).
- **Typed Contract:**
  - `ValidationStatus`: `ACCEPTED`, `UNSUPPORTED_CONTENT`, `CATEGORY_MISMATCH`, `UNCERTAIN`, `QUALITY_WARNING`.
  - `PCBValidationResult`: `status`, `allows_inference`, `requires_acknowledgement`, `is_blocked`, `inspection_performed` (`False` prior to PatchCore), `selected_category`, `predicted_category`, `category_confidence`, `category_scores`, `user_message`, `explanation`, `evidence`, `quality_issues`, `warnings`, `validation_latency_ms`, `gpu_used` (`False`), `input_sha256_prefix`, and `can_run_inference(warning_acknowledged)`.
- **Strict Separation from PatchCore:** `PCBInputValidator` never loads PatchCore memory banks, never computes nearest-neighbor patch distances, and never uses anomaly scores to decide input validity.

---

## 3. PCB Suitability Method (Multi-Cue CPU Gate)

`PCBInputValidator.validate(...)` evaluates six complementary cue families on CPU without modifying input pixels:

1. **Blank / Uniform / Unstructured Noise Check:** Rejects near-constant frames (`gray_std < 6.5` and `dynamic_range < 24`, or `near_flat_gradient_ratio > 0.96` with `center_edge_density < 0.015`) and uncorrelated static noise (`spatial_autocorr < 0.25`, `edge_density_all > 0.30`, `laplacian_var > 2000`).
2. **Screenshot / UI / Document / Diagram / Collage Indicators:** Computes a weighted `ui_document_score` combining:
   - `axis_aligned_edge_ratio` (strictly horizontal/vertical sharp edges in UI borders, text lines, tables, and boxes; `0.117–0.159` on VisA `dev_validation` PCBs vs `0.23–0.96` on charts/screenshots/docs),
   - `near_flat_gradient_ratio` (Sobel gradient `< 6.0`; `0.019–0.215` on VisA PCBs vs `0.22–1.00` on UI/docs),
   - `exact_flat_ratio` (identical adjacent RGB pixels),
   - `long_line_score` (max row/column Canny edge occupancy).
3. **Board-Region & Object-Occupancy Evidence:** Measures `center_edge_density` (inner 50% area), `border_edge_density` (outer 16 px frame), and `center_active_blocks` (number of 4x4 center sub-blocks with edge density `>= 0.04`).
4. **Frozen ResNet18 CPU Domain Prototype Similarity:** When verified `resnet18_imagenet1k_v1.pth` weights (matching SHA-256 `f37072fd...`) are present, extracts a single 512-D L2-normalized `avgpool` vector on CPU (`224 x 224`) and scores cosine similarity against `train_core` `0°` and `90°` prototypes for `pcb1`–`pcb4` (`max(s0, s90)`).
   - `max_pcb_sim < 0.75` -> `UNSUPPORTED_CONTENT`
   - `0.75 <= max_pcb_sim < 0.81` -> `UNCERTAIN`
   - Graceful structural fallback applies automatically when running synthetic unit tests with uninitialized `weights=None` bundles.
5. **Category Compatibility Check:** When `max_pcb_sim >= 0.85`, `predicted_cat != selected_cat`, and `category_margin >= 0.05`, returns `CATEGORY_MISMATCH` and blocks inference without silently switching the user's category.
6. **Non-Mutating Image-Quality Check (`QUALITY_WARNING`):** Checks low resolution (`min_side < 256` or `max_side < 384`), excessive blur (`laplacian_var < 15.0`), extreme dark/bright exposure (`mean_luma < 15` / `> 240` or `>85%` clipped pixels), and low centered board texture (`center_edge_density < 0.08` or `center_active_blocks < 6`). Requires explicit operator checkbox acknowledgement before enabling **Inspect PCB**.

---

## 4. Negative and Positive Evaluation Datasets

All evaluations used strictly permitted development data (`val_normal` and `dev_validation`); `final_test` was never accessed.

- **Positive Collection:**
  - `543` `val_normal` + `160` `dev_validation` = **`703` permitted VisA PCB1–PCB4 images** (`80` anomalous boards in `dev_validation`, `623` normal boards across `val_normal` + `dev_validation`), covering both HC-SR04 orientations (180° flips), `pcb3` green-mat boards, and `pcb4` dark-felt boards.
  - **`1,280` synthetic perturbation stress tests** on `dev_validation` (`160` images x 8 transforms: `orig`, `rot90`, `rot180`, `rot270`, `crop_75pct`, `bright_+30`, `dark_-30`, `resize_512`).
- **Real Non-PCB Figures (`21` repository PNGs):** Charts, ROC curves, boxplots, and multi-panel PCB contact sheets under `docs/`.
- **Synthetic Negative Fixtures (`15` categories generated locally with Pillow/OpenCV):**
  - Light-canvas CircuitSentry dashboard screenshot (reproducing the Phase 4E defect),
  - Dark Glacier Blue CircuitSentry dashboard screenshot,
  - Light/dark UI screenshots with small (`240x180`) and large (`520x360`) embedded PCB photos,
  - JPEG-compressed (`Q=75`) UI screenshot with embedded PCB photo (`380x280`),
  - Desktop screenshot, website screenshot, document/report page, flowchart diagram, 2x2 PCB collage, unrelated electronics proxy, unrelated outdoor scene proxy, blank white, blank black, and random noise.

---

## 5. Screenshot & Negative Rejection Results

| Evaluation Subset | Samples | Rejected (`UNSUPPORTED_CONTENT`) | Accepted / Warned | Notes |
|---|---:|---:|---:|---|
| Real repository PNG figures (incl. PCB contact sheets) | `21` | **`21 / 21` (100%)** | `0` | All rejected prior to PatchCore |
| Synthetic UI screenshots (light, dark, embedded PCB, JPEG Q=75) | `5` | **`5 / 5` (100%)** | `0` | Displays exact Task 7 message |
| Synthetic desktop, website, doc, diagram, collage | `5` | **`5 / 5` (100%)** | `0` | `ui_document_score` + ResNet18 cue |
| Synthetic unrelated scenes, blank, random noise | `5` | **`5 / 5` (100%)** | `0` | Zero PatchCore invocations |

---

## 6. Category Compatibility

Evaluated across all `160` `dev_validation` images against all `3` non-matching categories (`480` mismatch pairs):

- **Within-Category Recognition (`703` `val_normal` + `dev_validation`):** `703 / 703` (`100.0%`) top-1 prototype match (`min_same_sim = 0.8268` on `pcb1/Anomaly/041.JPG`, `min_margin = 0.0421`).
- **Cross-Category Mismatch Detection (`480` `dev_validation` pairs):** **`477 / 480` (`99.38%`)** flagged as `CATEGORY_MISMATCH`.
  - The only `3` missed mismatches occurred on `pcb1/Anomaly/041.JPG` (missing both circular ultrasonic transducer cans, `10.32%` defect area), where `max_pcb_sim = 0.8247` fell conservatively below the `0.85` mismatch-blocking confidence threshold (correctly predicting `pcb1` as best match without issuing a hard mismatch block).

---

## 7. False Accepts and False Rejects

- **Clean & Perturbed Positive Acceptance (`703` `val_normal` + `dev_validation`):** **`703 / 703` `ACCEPTED` (`0` false rejects, `0` false quality warnings)**.
- **Positive Stress Tests (`160` `dev_validation` x `8` transforms = `1,280` images):** **`1,280 / 1,280` `ACCEPTED` (`0` false rejects)** across `orig`, `rot90`, `rot180`, `rot270`, `crop_75pct`, `bright_+30`, `dark_-30`, and `resize_512`.
- **Negative Collection (`21` real figures + `15` synthetic negatives = `36` negatives):** **`0` false accepts**.
- **Documented Edge Behavior:** Applying extreme synthetic blur (`25x25` Gaussian blur, `sigma=7.0`, `laplacian_var=1.69`) degrades ResNet18 similarity to `0.7459 < 0.75`, shifting the image from `QUALITY_WARNING` (`15x15`, `sigma=3.5`) or `UNCERTAIN` (`19x19`, `sigma=5.4`, `sim=0.7845`) into `UNSUPPORTED_CONTENT`.

---

## 8. Validation Latency & Resource Usage

- **Validator Initialization (`PCBInputValidator`):** `~126–177 ms` once at server startup (cached via `@st.cache_resource`).
- **Per-Image Validation Latency (CPU-only):**
  - Raw JPEG/PNG bytes (full decode + verify + cues + ResNet18 CPU across `703` images): **`98.21 ms` mean**, **`96.88 ms` median**, **`108.51 ms` p95**.
  - Pre-decoded `rgb_preview` (as executed in Streamlit after `validate_uploaded_bytes`, across `160` `dev_validation` images): **`88.95 ms` mean**, **`87.88 ms` median**, **`95.80 ms` p95**.
- **GPU Usage During Validation:** **`0.0000 MB` CUDA delta**, `gpu_used = False` on every call.
- **Python Traced Memory:** `1.27 MB` steady-state overhead (`97.97 MB` peak during full ResNet18 load + validation sweep).

---

## 9. UI Integration (`app/streamlit_app.py`, `app/components/validation.py`, `app/components/model_loader.py`)

- **Strict Pre-Inference Gating:** Upload triggers `validate_uploaded_bytes(...)` -> `validate_pcb_suitability(...)` on CPU. `cs_inspection_performed` stays `False` and **Inspect PCB** stays `disabled=True` for `UNSUPPORTED_CONTENT`, `CATEGORY_MISMATCH`, `UNCERTAIN`, and unacknowledged `QUALITY_WARNING`.
- **Exact Rejection Copy & Distinct Visual States:**
  - `UNSUPPORTED_CONTENT` renders `.cs-val-unsupported` (crimson `#EF4444` border) with the exact required message (`"Unsupported image detected. ... No AI inspection was performed and no anomaly score was generated."`).
  - `CATEGORY_MISMATCH` uses rose-coral (`.cs-val-mismatch`), `UNCERTAIN` uses sky-cyan (`.cs-val-uncertain`), `QUALITY_WARNING` uses gold-yellow (`.cs-val-quality`) with an explicit acknowledgement checkbox (`cs_ack_quality_warning_<nonce>`), and `ACCEPTED` uses emerald (`.cs-val-accepted`), keeping amber `.cs-decision-review` exclusively for valid PCB `REVIEW` results.
- **Stale State Invalidation:** Changing the uploaded image, clicking `x`, clicking **Clear Inspection**, or switching the PCB category immediately clears `cs_result`, `cs_inspection_performed`, and acknowledgement state.

---

## 10. Glacier Blue Dark Theme Correction

Restored consistent dark Glacier Blue industrial styling across `.streamlit/config.toml`, `app/components/design_tokens.py`, `app/components/styles.py`, `app/components/brand.py`, `app/components/overview.py`, `app/components/model_intelligence.py`, `app/components/rendering.py`, `app/streamlit_app.py`, and `app/README.md`:

- **Streamlit Base Theme (`.streamlit/config.toml`):** `base = "dark"`, `backgroundColor = "#0A1F44"`, `secondaryBackgroundColor = "#0D3E7C"`, `primaryColor = "#5BAFF9"`, `textColor = "#EAF6FF"`.
- **Palette Surfaces:** Midnight Blue (`#0A1F44` / `#071631`) main canvas and sidebar; Deep Ocean (`#0D3E7C`) cards, uploader dropzone, result panels, expanders, tables, and footer; Electric Blue (`#1579E6`) -> Glacier Blue (`#5BAFF9`) primary gradient buttons; Ice Blue (`#B9DEFF`) secondary copy; Arctic White (`#EAF6FF`) headings and KPI values.
- **Preserved Preview Fix:** `.st-key-cs_upload_preview_box [data-testid="stImageContainer"] img` retains `width: auto !important; max-width: 100% !important; height: auto !important; object-fit: contain !important;`.

---

## 11. Automated Test Results

Executed `.\.venv\Scripts\python.exe -B -m pytest tests\ -v` after all final edits:

- **Result:** **`48 passed in 24.09s`** (`0` failed, `0` skipped), covering:
  - All existing unit/integration/split-guard tests (`test_classical_baselines.py`, `test_patchcore_pipeline.py`, `test_release_bundle.py`, `test_visa_splits.py`, `test_classical_features.py`, `test_inference_engine.py`, `test_padim.py`, `test_patchcore_components.py`, `test_patchcore_phase2b2.py`, `test_phase3_final_benchmark_guard.py`).
  - `tests/unit/test_input_validation.py` (`5` tests): `final_test` guard, negative rejections with exact message and `gpu_used=False`, normal/anomalous `PCB1`–`PCB4` across 4 orientations (`0°/90°/180°/270°`), embedded-PCB screenshot rejection, category mismatch, quality warnings, `UNCERTAIN` handling, and `CircuitSentryEngine.inspect` spy confirming zero PatchCore calls on rejected/uncertain uploads.
  - `tests/integration/test_streamlit_app.py` (`10` tests): Upload gating, screenshot rejection inside UI, stale-result invalidation on upload/category change, dark Glacier Blue CSS/config checks, real `circuitsentry_v1` workflow (`REVIEW` on anomalous `004.JPG`, `NO_ALERT_ABOVE_THRESHOLD` on normal `0011.JPG`, mismatch on `pcb2`), and VRAM stability.

---

## 12. ML Model Preservation & Checksums

- **Release Parity (`.\.venv\Scripts\python.exe -B scripts\package_circuitsentry_v1.py --verify-only`):** Passed (`max_abs_diff <= 0.000748`, `0` decision mismatches across `160` `dev_validation` images).
- **All `16 / 16` SHA-256 Checksums in `artifacts/model_release/circuitsentry_v1/checksums/SHA256SUMS` Verified Identical:**
  - `backbone/resnet18_imagenet1k_v1.pth`: `f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec`
  - `categories/pcb1/calibration.json`: `6cb4e8de3305cb169381049955033ffff107b788cb92e38d9edd48ed8b5fed68`
  - `categories/pcb1/memory_bank.npz`: `33c792d2c3b4e6e2aca4f5a82da51839e8e39d7737143e6f99b032f7369572fd`
  - `categories/pcb1/metadata.json`: `6e8d821dd7ccdb68c06aee202eb5b7c68c4dbfc10095d3d901fa7bd82d13dcfb`
  - `categories/pcb2/calibration.json`: `2a3aae1d52e163423179eaa4c966d49df1abb92da0dca1e8c9252a8c0ae29b47`
  - `categories/pcb2/memory_bank.npz`: `ad3f985850d7b37d61201b5fc651ff266a31968c1d015052dee961401192a482`
  - `categories/pcb2/metadata.json`: `c0f7bf1e941fdd10c975446450de40c3a9ab6ac1df636957eaefc97ff9847a06`
  - `categories/pcb3/calibration.json`: `b9f0f28b460b9a6a4a4b2b6ad1e7a1e407c8a9901ea274f696926def657bc01e`
  - `categories/pcb3/memory_bank.npz`: `79cff7b15d35a99681031b7087de2d4d79b34e6d319dc96c4fa9cec52c2aa95e`
  - `categories/pcb3/metadata.json`: `fb44ceb6389162ee9533b6a24b07a3d07ac0e7e5a42766bb635d2014b2d5994b`
  - `categories/pcb4/calibration.json`: `8fc508e6abb599508d16b7d4c1e7b9a86b6b02e76d58347550b31cbc81b8ef09`
  - `categories/pcb4/memory_bank.npz`: `b7b5ca19aae5a4968184c58ee7b2355ca5ad113433a017322b09da7d1919b149`
  - `categories/pcb4/metadata.json`: `5ab1966f74fde6dea0cd304692edd44bf32524a05b96c1b0afdc48182e090d29`
  - `configs/inference.yaml`: `7ae8406cb6803e4c585f74485e7e6982ec71bc7b4086ae922d247351ea092dfa`
  - `manifest.json`: `c3168bc1a4583886821de335527939a81ccf5d315860ed65e9e08da6468f767e`
  - `README.md`: `5b1956a69e05bd75f6ee5fb54b27b1392391bc08074427eb10e545192419d637`
- **Lockfile & Dependencies:** `requirements/windows-py312-cu132.lock.txt` SHA-256 unchanged (`3930d5b4a9315793abbdf9e8ea17838c841b75836d827f61cf6ed0f864b590ee`); `pip check` reported `No broken requirements found.`

---

## 13. Known Limitations

1. **Limited Real-World Negative Dataset:** Aside from the `21` repository figures and synthetic screenshots/documents/proxies, this repository contains no external real-world photo corpus (e.g., ImageNet/COCO photographs, arbitrary third-party PCBs photographed on desks, or varied real-world camera backgrounds). Broad open-world PCB vs. non-PCB generalization cannot be claimed from synthetic fixtures alone.
2. **Fixture-Dependent Domain Prototypes:** `train_core` prototypes reflect VisA acquisition conditions (consistent centered framing and workbench mats). Valid PCB1–PCB4 boards photographed against drastically different cluttered backgrounds or extreme oblique angles could trigger `UNCERTAIN` or `UNSUPPORTED_CONTENT`.
3. **Browser Automation Unavailability:** Live HTTP endpoints (`/_stcore/health` `200 ok`, `/` `200`) were verified, while Chrome DevTools MCP (`DevToolsActivePort` missing) and headless Chromium (`exit code 13`) could not attach/launch in this environment. Visual browser screenshots require manual capture.

---

## 14. Additional Negative Data Needed for Stronger Validation

To train or calibrate a broader open-set PCB gate beyond conservative VisA prototype + UI/structural checks, collect:

1. Real OS/browser screenshots of CircuitSentry AI (Windows/macOS/Linux, light & dark themes, multiple DPI scales).
2. Real photographs of **other PCBs** (Arduino, Raspberry Pi, ESP32, power supplies, motherboards) to test out-of-category rejection.
3. Real natural/office/desk photographs (keyboards, hands, tools, workbenches without PCBs, cables, multimeters).
4. Tightly cropped vs. wide-field VisA-compatible captures of HC-SR04, IR obstacle, and TP4056 boards taken under varied lighting and backgrounds.

---

## 15. Manual Acceptance Instructions

1. Start the local application:
   ```powershell
   .\.venv\Scripts\python.exe -m streamlit run app\streamlit_app.py
   ```
2. Open `http://localhost:8501` in Chrome/Edge and confirm the **Glacier Blue dark identity**:
   - **Overview:** Dark Midnight Blue (`#0A1F44`) canvas & sidebar, Deep Ocean (`#0D3E7C`) cards, Electric-to-Glacier Blue gradient **Start Inspection** CTA, crisp `#EAF6FF` / `#B9DEFF` text, zero pale/white main canvas.
   - **Model Intelligence:** Dark 7-stage SVG pipeline, dark cards, and dark specification table.
   - **Inspect PCB:** Dark dropzone and empty scanner card.
3. **Test Screenshot Rejection:** Take a screenshot of the running app (or upload any screenshot/document PNG), upload it under **Inspect PCB**, and verify:
   - Status shows `[UNSUPPORTED IMAGE] Input Validation Rejected` (crimson banner, NOT `REVIEW` amber) with the exact `"Unsupported image detected..."` message.
   - **Inspect PCB** button is disabled and no anomaly score or heatmap is generated.
4. **Test Valid Normal & Anomalous PCBs:**
   - Upload `data/raw/visa/extracted/pcb1/Data/Images/Normal/0011.JPG` -> `ACCEPTED` -> click **Inspect PCB** -> `NO_ALERT_ABOVE_THRESHOLD`.
   - Upload `data/raw/visa/extracted/pcb1/Data/Images/Anomaly/004.JPG` -> `ACCEPTED` -> click **Inspect PCB** -> `REVIEW` with dark result cards.
   - Upload `data/raw/visa/extracted/pcb3/Data/Images/Normal/0001.JPG` while `pcb1` is selected -> `CATEGORY_MISMATCH` warning blocking inference until category is updated.
5. **Test Stale-Result Invalidation:** Replace the uploaded image or change the sidebar category after an inspection and confirm previous results disappear immediately.
