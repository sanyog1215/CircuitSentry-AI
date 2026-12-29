# CircuitSentry AI — Local PCB Visual Inspection Application

Local interactive Streamlit application backed by the frozen `circuitsentry_v1` PatchCore `1%` inference engine (`v1.0.0`).

## Interface Structure

The application uses the Glacier Blue light-dark contrast shell (`#EAF6FF` ice canvas, `#0A1F44` dark navy sidebar with `#0D3E7C` telemetry cards, `#FFFFFF` cards with `#B9DEFF` borders, `#0A1F44` / `#0D3E7C` typography, and `#1579E6`–`#5BAFF9` Electric-to-Glacier Blue gradient primary actions) with query-parameter top navigation (`?page=overview`, `?page=inspect`, `?page=model`), context-aware sidebar telemetry cards, pre-inference PCB suitability validation (`PCBInputValidator`), and a unified footer across three sections:

1. **Overview:** Industrial hero banner (`"Intelligence at every pixel."`) with animated circuit SVG, live model release and hardware status, four distinct system cards, and historical Phase 3 VisA `PCB1`–`PCB4` benchmark highlights.
2. **Inspect PCB:** Primary human-in-the-loop inspection workflow — context-aware sidebar category selection (`PCB1`–`PCB4`), in-memory image upload, aspect-preserving pre-inference preview, gated **Inspect PCB** action with scanning feedback, `REVIEW` / `NO_ALERT_ABOVE_THRESHOLD` decision card, 3-panel anomaly visualization (**Original PCB**, **Anomaly Response**, **Inspection Overlay**), and technical metadata.
3. **Model Intelligence:** Seven-stage pipeline architecture diagram (`PCB Image` -> `ResNet18` -> `Layer2 + Layer3` -> `Patch Embeddings` -> `Category Memory Bank` -> `Nearest-Neighbour Distance` -> `Anomaly Map`), per-category release table, VisA `CC BY 4.0` attribution, and known technical limitations.

## Prerequisites

1. Python `3.12.10` virtual environment (`.venv`) with verified PyTorch CUDA foundation and `requirements/vision-base.txt` + `requirements/app-ui.txt` installed (`streamlit==1.69.0`).
2. Packaged model release bundle verified at `artifacts/model_release/circuitsentry_v1/`:
   ```powershell
   .\.venv\Scripts\python.exe -B scripts\package_circuitsentry_v1.py --verify-only
   ```

## Starting & Stopping Locally

Start from the project root in PowerShell (binds strictly to `http://localhost:8501` per `.streamlit/config.toml` with telemetry disabled):

```powershell
.\.venv\Scripts\python.exe -m streamlit run app\streamlit_app.py
```

Press `Ctrl+C` in the terminal to stop the server.

## Privacy & Safety Notes

- Uploaded images remain strictly in temporary session RAM and are never persisted or transmitted externally.
- Explicit category selection (`PCB1`–`PCB4`) is required; automatic category classification and ROI cropping remain disabled.
- `REVIEW` and `NO_ALERT_ABOVE_THRESHOLD` support human inspection only and are not certified manufacturing quality-control pass/reject rulings.
