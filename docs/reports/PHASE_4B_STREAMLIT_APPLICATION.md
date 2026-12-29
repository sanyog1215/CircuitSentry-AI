# PHASE 4B — INTERACTIVE PCB INSPECTION APPLICATION (STREAMLIT)

**Project:** CircuitSentry AI  
**Application Entrypoint:** `app/streamlit_app.py`  
**Modular Components:** `app/components/` (`config.py`, `model_loader.py`, `validation.py`, `rendering.py`, `results.py`, `about.py`)  
**Engine Integration:** `src/circuitsentry/inference/engine.py` (`CircuitSentryEngine`, `circuitsentry_v1`)  
**Status:** Complete — Local inspection app verified via live localhost server check and `AppTest` integration suite; awaiting Phase 4B architecture review

---

## 1. Application Architecture

The application wraps the frozen `circuitsentry_v1` PatchCore `1%` inference engine inside a modular, single-pipeline Streamlit interface (`no duplicated PatchCore code`, `no database`, `no FastAPI`, `no public hosting`):

```text
app/
├── __init__.py
├── README.md
├── streamlit_app.py              # Session-scoped orchestration & explicit Inspect button gate
└── components/
    ├── __init__.py
    ├── config.py                 # Bundle discovery, upload caps, sanitized filename helper, industrial CSS
    ├── model_loader.py           # Offline manifest loader + thread-safe @st.cache_resource engine cache
    ├── validation.py             # Lossless in-memory upload validation (size, format, PIL decode, dims)
    ├── rendering.py              # Industrial header, sidebar controls, INFERNO continuous heatmap renderer
    ├── results.py                # Decision banner, 4 metric tiles, 3-column visuals, technical expander
    └── about.py                  # PatchCore methodology, VisA CC BY 4.0 attribution, prototype disclaimer

.streamlit/
└── config.toml                   # Localhost binding (127.0.0.1/localhost:8501), telemetry off, dark theme
```

---

## 2. UI Design & User Experience

- **Theme & Header:** Clean dark industrial styling (`.streamlit/config.toml` + restrained `#161B22` bordered panels, monospace telemetry pills) displaying `CircuitSentry AI`, `Industrial PCB Visual Inspection`, release version (`circuitsentry_patchcore_1pct v1.0.0`), and live device status (`CUDA (NVIDIA GeForce RTX 5060 Laptop GPU)` or `CPU`).
- **Sidebar (`render_sidebar`):**
  - **Explicit Category Selector:** Dropdown covering `pcb1`, `pcb2`, `pcb3`, and `pcb4` with human-readable descriptions; automatic category detection is intentionally absent.
  - **Frozen Model Profile:** Reads directly from `artifacts/model_release/circuitsentry_v1/manifest.json` (backbone, resolution, selected bank shape, `val_p95` threshold, preloaded bank counter `4 / 4`).
  - **Instructions & Privacy Note:** Four-step inspection guide plus session-only memory guarantee.
- **Inspection Workspace & Gating:**
  - Accepts `JPG`, `JPEG`, `PNG`, `BMP`, `TIFF`, `WEBP` uploads up to `25 MB`.
  - Uploading renders only an image preview, sanitized basename, file size, and `W x H` dimensions — **never running inference automatically**.
  - Explicit **Inspect PCB** primary button triggers `engine.inspect(...)`; **Clear Inspection** clears session-scoped outputs and resets the uploader.
- **Result Display (`render_inspection_results`):**
  - Two explicit decision states: **`REVIEW`** (`anomaly_score >= val_normal p95`) and **`NO_ALERT_ABOVE_THRESHOLD`** (`< p95`), with clear notices that `NO_ALERT_ABOVE_THRESHOLD` never certifies a board defect-free or authorizes auto-rejection/approval.
  - Displays three aligned panels (`width="stretch"`): **1. Original PCB Image**, **2. Predicted Anomaly Heatmap (`COLORMAP_INFERNO`)**, **3. Original Image + Anomaly Overlay (`COLORMAP_JET`)**, accompanied by: *"The anomaly heatmap represents model response and does not guarantee exact defect boundaries."*
  - Expandable **Technical Details** section presenting raw Euclidean patch distance (never `%` or probability), `val_p95` image threshold, `pix_p99.5` reference threshold, latency, dimensions, processing device, ROI status (`Disabled`), and non-blocking input-quality warnings.
- **About Panel (`render_about_panel`):** Documents PatchCore `1%` normal-only methodology, VisA `PCB1–PCB4` `CC BY 4.0` attribution, known limitations, and explicit prototype/non-certified QC disclaimer.

---

## 3. Model Integration & Thread-Safe Caching Strategy

- **Single Shared Offline Engine (`@st.cache_resource`):** `_load_cached_engine_instance(bundle_dir_str)` loads `CircuitSentryEngine(..., device="auto", verify_checksums=True, preload_categories=True)` once per Streamlit server process, validating `SHA256SUMS` and preloading ResNet18 (`IMAGENET1K_V1`) plus all four category memory banks (`pcb1`–`pcb4`).
- **Concurrency Safety Update:** Added `threading.RLock()` (`self._lock`) inside `src/circuitsentry/inference/engine.py` around category state reads/loads (`load_category`, `loaded_categories`) and the shared PyTorch GPU forward + NN pass in `inspect()`. All input image arrays, preprocessed tensors, `anomaly_map`, and `anomaly_overlay` arrays remain strictly local to each call. Zero preprocessing, scoring, or calibration parameters were altered.
- **Corrupt Bundle Fail-Closed:** `load_engine_safely()` catches `BundleIntegrityError`, `FileNotFoundError`, and corrupt JSON/YAML errors cleanly, rendering a clear operator error notice without attempting network weight downloads.

---

## 4. Dependency Versions & Environment Integrity

- Verified compatibility on Python `3.12.10` (`win_amd64`) via `pip install streamlit==1.69.0 --dry-run` before installation: zero existing vision/PyTorch dependencies were downgraded, upgraded, or replaced (`torch==2.16.0+cu132`, `torchvision==0.29.2+cu132`, `numpy==2.5.5`, `scipy==1.18.1`, `pandas==3.1.2`, `scikit-learn==1.10.0`, `opencv-python-headless==5.1.0.95`, `pillow==13.0.0`, `scikit-image==0.26.0`).
- Installed `streamlit==1.69.0` cleanly with required pure UI/serving transitive packages (`altair==6.4.0`, `pyarrow==26.0.1`, `pydeck==0.9.4`, `starlette==1.11.2`, `uvicorn==0.58.0`, etc.), confirmed by `python -m pip check` (`No broken requirements found.`) and live RTX 5060 CUDA verification.
- Recorded direct UI dependency in `requirements/app-ui.txt` and refreshed `requirements/windows-py312-cu132.lock.txt` (`83` freeze lines).

---

## 5. Inspection Workflow, Input Validation & Privacy Guarantees

- **Validation (`app/components/validation.py`):** Rejects empty (`0`-byte), oversized (`>25 MB`), disallowed-extension, corrupt/unreadable, non-image, and tiny (`<64 px`) uploads before inference without mutating input brightness, sharpness, or geometry. Suspicious traversal filenames (e.g., `../../path/name.png`) are reduced to a sanitized display basename and never touched as filesystem paths.
- **ROI Policy:** `roi_config=None` is enforced on every UI call, preserving exact Phase 3 full-image behavior.
- **Zero Persistence & Local Privacy:** Uploaded bytes and results live strictly in `st.session_state` RAM; nothing is written to `data/raw/`, temp upload folders, or external databases; `browser.gatherUsageStats = false` disables Streamlit telemetry.

---

## 6. Verification, Visual Quality & Test Results

### Live Local Server & Browser QA Note
- Launched `.\.venv\Scripts\python.exe -m streamlit run app\streamlit_app.py --server.address localhost --server.port 8501 --server.headless true` and verified live HTTP endpoints:
  - `GET http://localhost:8501/_stcore/health` -> HTTP `200` (`ok`)
  - `GET http://localhost:8501/` -> HTTP `200` (`2,943` bytes HTML shell)
- **Browser MCP Availability Note:** Live Chrome DevTools inspection could not connect because Chrome remote debugging was not active on the host machine (`DevToolsActivePort` missing). Accordingly, visual/layout and interactive workflow verification was completed via Streamlit's `streamlit.testing.v1.AppTest` headless integration framework (and verified `width="stretch"` non-deprecated responsive Streamlit 1.69.0 containers with narrow-screen flex CSS wrapping).

### Example Permitted `dev_validation` End-to-End Inspections (`pcb1`, `1404 x 1070 px`)
- **Anomalous (`pcb1/Data/Images/Anomaly/004.JPG`, `bent`):** `score = 2.726639 >= 1.716931` (`val_p95`) -> **`REVIEW`**, `dims = 1404x1070`, `warnings = ()` (`330.70 ms` first-call CUDA warmup).
- **Normal (`pcb1/Data/Images/Normal/0011.JPG`):** `score = 1.518235 < 1.716931` (`val_p95`) -> **`NO_ALERT_ABOVE_THRESHOLD`**, `dims = 1404x1070`, `warnings = ()` (`12.16 ms` warm GPU latency).

### Automated Test Suite (`pytest tests\ -v`)
- **`39 passed in 17.56s`** (`0` failed, `0` skipped), including `6` new Streamlit integration/concurrency tests in `tests/integration/test_streamlit_app.py`:
  1. App startup, explicit `pcb1`–`pcb4` selection, upload gating before `Inspect PCB`, long path-traversal filename sanitization, category switching invalidation, `Clear Inspection`, and `NO_ALERT_ABOVE_THRESHOLD` workflow.
  2. `REVIEW` threshold decision rendering, disclaimer note verification, and technical metadata panel fields.
  3. Corrupt upload error banner and tampered `circuitsentry_v1` checksum fail-closed banner (`CIRCUITSENTRY_BUNDLE_DIR` override).
  4. Unit validation checks confirming empty/corrupt/oversized/tiny/disallowed-extension rejection and zero raw disk persistence.
  5. `@st.cache_resource` single-instance engine identity (`eng1 is eng2`) and `4`-worker `ThreadPoolExecutor` concurrent multi-category inference determinism.
  6. Live `circuitsentry_v1` app startup and real `dev_validation` `004.JPG` (`REVIEW`) -> `0011.JPG` (`NO_ALERT_ABOVE_THRESHOLD`) workflow.

---

## 7. Hardware Resource Observations

- **GPU Footprint:** Cached engine preloads ResNet18 + all 4 category banks at **`89.85 MB`** allocated VRAM and peaks at **`257.52 MB`** during inference on the `RTX 5060 Laptop GPU` (`8 GB` VRAM).
- **Warm Single-Image UI Inference Latency:** **`~12–22 ms/image`** on GPU (after initial CUDA warmup `~330 ms`).

---

## 8. Known Limitations & Local Startup Instructions

1. **Same Model Scope & Limitations as `circuitsentry_v1`:** Operator must select the correct PCB category; fixture-mat artifacts outside the board silhouette can elevate full-image scores; `NO_ALERT_ABOVE_THRESHOLD` does not prove zero defects; application is a non-certified prototype.
2. **Start Locally (`localhost:8501` only):**
   ```powershell
   .\.venv\Scripts\python.exe -m streamlit run app\streamlit_app.py
   ```
3. **Stop Application:** Press `Ctrl+C` in the terminal.
