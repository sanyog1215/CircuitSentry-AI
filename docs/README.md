# CircuitSentry AI — Documentation Index

Central navigation hub for governance, dataset licensing, architecture specifications, phase reports, and curated UI screenshots.

---

## Governance, Architecture & Dataset Attribution

- **Project Charter:** [PROJECT_CHARTER.md](PROJECT_CHARTER.md)
- **Architecture Overview:** [architecture/README.md](architecture/README.md)
- **Leakage-Aware Evaluation Protocol:** [decisions/ADR-001-EVALUATION-PROTOCOL.md](decisions/ADR-001-EVALUATION-PROTOCOL.md)
- **VisA Dataset Card (PCB1–PCB4):** [dataset/VISA_DATASET_CARD.md](dataset/VISA_DATASET_CARD.md)
- **VisA Official Dataset License (CC BY 4.0):** [dataset/LICENSE-DATASET](dataset/LICENSE-DATASET)

---

## Phase-by-Phase Engineering & Research Reports

| Phase | Report | Summary |
|---|---|---|
| **0** | [PHASE_0_ENVIRONMENT_AUDIT.md](reports/PHASE_0_ENVIRONMENT_AUDIT.md) | Windows Python 3.12 environment audit and workspace scaffolding |
| **0B1** | [PHASE_0B1_PYTORCH_FOUNDATION.md](reports/PHASE_0B1_PYTORCH_FOUNDATION.md) | PyTorch CUDA (`cu132`) foundation verification |
| **0B2** | [PHASE_0B2_VISION_FOUNDATION.md](reports/PHASE_0B2_VISION_FOUNDATION.md) | Scientific computing and OpenCV/Pillow/scikit-learn baseline lock |
| **1A** | [PHASE_1A_DATASET_AUDIT.md](reports/PHASE_1A_DATASET_AUDIT.md) | VisA `pcb1`–`pcb4` acquisition, SHA-256 verification, and manifest registration |
| **1B** | [PHASE_1B_PCB_EDA.md](reports/PHASE_1B_PCB_EDA.md) | Exploratory data analysis across 4,416 PCB images and 400 multi-class masks |
| **1C** | [PHASE_1C_EVALUATION_PROTOCOL.md](reports/PHASE_1C_EVALUATION_PROTOCOL.md) | Near-duplicate grouping and leakage-free split generation (`train_core`, `val_normal`, `dev_validation`, `final_test`) |
| **2A** | [PHASE_2A_CLASSICAL_BASELINE.md](reports/PHASE_2A_CLASSICAL_BASELINE.md) | Handcrafted CV baselines (Color+Texture+HOG, PCA, Isolation Forest / OC-SVM) |
| **2B1** | [PHASE_2B1_PATCHCORE_PCB2.md](reports/PHASE_2B1_PATCHCORE_PCB2.md) | Initial PatchCore `pcb2` pilot |
| **2B1.1** | [PHASE_2B1_1_PATCHCORE_TECHNICAL_AUDIT.md](reports/PHASE_2B1_1_PATCHCORE_TECHNICAL_AUDIT.md) | Post-crop Gaussian smoothing and padding-bleed technical audit |
| **2B2** | [PHASE_2B2_PATCHCORE_FOUR_CATEGORY.md](reports/PHASE_2B2_PATCHCORE_FOUR_CATEGORY.md) | Four-category PatchCore ablation (`1%` vs `5%`, ResNet18 vs WRN50-2) |
| **2C** | [PHASE_2C_PADIM_FOUR_CATEGORY.md](reports/PHASE_2C_PADIM_FOUR_CATEGORY.md) | Four-category PaDiM (`128-D` Cholesky) benchmark |
| **2C.1** | [PHASE_2C_1_MODEL_SELECTION_RECONCILIATION.md](reports/PHASE_2C_1_MODEL_SELECTION_RECONCILIATION.md) | Pre-registered model selection and threshold freeze prior to `final_test` |
| **3** | [PHASE_3_FINAL_BENCHMARK.md](reports/PHASE_3_FINAL_BENCHMARK.md) | Frozen evaluation on the `641`-image clean `final_test` partition |
| **4A** | [PHASE_4A_MODEL_PACKAGING.md](reports/PHASE_4A_MODEL_PACKAGING.md) | Offline `circuitsentry_v1` bundle packaging and `CircuitSentryEngine` |
| **4B** | [PHASE_4B_STREAMLIT_APPLICATION.md](reports/PHASE_4B_STREAMLIT_APPLICATION.md) | Local Streamlit inspection application and concurrency safety |
| **4C** | [PHASE_4C_UI_ACCEPTANCE.md](reports/PHASE_4C_UI_ACCEPTANCE.md) | Native aspect-ratio preview fix and 12-step state machine verification |
| **4D** | [PHASE_4D_VISUAL_DESIGN.md](reports/PHASE_4D_VISUAL_DESIGN.md) | Three-section industrial interface and custom SVG brand system |
| **4D.1** | [PHASE_4D_1_GLACIER_BLUE_REFINEMENT.md](reports/PHASE_4D_1_GLACIER_BLUE_REFINEMENT.md) | Glacier Blue design tokens and motion polish |
| **4E** | [PHASE_4E_INPUT_VALIDATION.md](reports/PHASE_4E_INPUT_VALIDATION.md) | Independent CPU-only `PCBInputValidator` (screenshot/mismatch/quality gating) |
| **4E.1** | [PHASE_4E_1_LIGHT_THEME_RESTORATION.md](reports/PHASE_4E_1_LIGHT_THEME_RESTORATION.md) | Glacier Blue light-canvas / dark-sidebar restoration, expand control, and upload zone |
| **5A** | [PHASE_5A_GITHUB_RELEASE_AUDIT.md](reports/PHASE_5A_GITHUB_RELEASE_AUDIT.md) | Public GitHub release audit, licensing assessment, and commit plan |
| **5A.1** | [PHASE_5A_1_RELEASE_READINESS.md](reports/PHASE_5A_1_RELEASE_READINESS.md) | Final repository cleanup, MIT/third-party notices, path sanitization, and staging manifest |

---

## Curated Application Screenshots (`docs/assets/`)

- [overview_dashboard.png](assets/overview_dashboard.png) — Overview dashboard with refined dark `#0A1F44` sidebar, live telemetry, and animated hero circuit
- [inspect_upload_zone.png](assets/inspect_upload_zone.png) — Inspect PCB Workspace with drag-and-drop zone and optional local-path loader
- [screenshot_rejection_gate.png](assets/screenshot_rejection_gate.png) — Pre-inference `UNSUPPORTED_CONTENT` rejection of an uploaded UI screenshot
- [pcb_review_localization.png](assets/pcb_review_localization.png) — `REVIEW` decision and Inferno spatial localization on an anomalous `pcb1` board
- [pcb_within_threshold.png](assets/pcb_within_threshold.png) — `NO_ALERT_ABOVE_THRESHOLD` decision on a nominal `pcb1` board
- [model_intelligence.png](assets/model_intelligence.png) — Model Intelligence 7-stage PatchCore architecture view

---

## Product Demonstration Media (`docs/media/`)

- [circuitsentry_ai_demo.mp4](media/circuitsentry_ai_demo.mp4) — 90-second (`1080p`, `30 FPS`, H.264) live walkthrough of the Glacier Blue Streamlit application
- [circuitsentry_ai_demo_poster.png](media/circuitsentry_ai_demo_poster.png) — `1920×1080` showcase poster thumbnail for the README demo link
- [circuitsentry_ai_demo.srt](media/circuitsentry_ai_demo.srt) — SubRip caption file synchronized to the 90-second demonstration
