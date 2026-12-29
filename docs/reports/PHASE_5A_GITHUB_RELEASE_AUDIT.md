# Phase 5A — Fast-Track GitHub Release Audit

**Project:** CircuitSentry AI  
**Audit Scope:** Full repository structure, `.gitignore` & security posture, model/dataset redistribution rights, `README.md`, `docs/README.md`, `docs/assets/`, reproducibility, and pre-publication Git plan  
**Status:** Release preparation complete (`0` Git commits, `0` remotes, `0` pushes performed — awaiting user approval)

---

## 1. Recommended Public Repository Structure

After updating `.gitignore` to exclude `artifacts/model_release/`, the trackable public repository contains **`210` files (~`58.3 MB`)** organized cleanly as:

```text
CircuitSentry_AI/
├── .gitattributes
├── .gitignore
├── .streamlit/config.toml
├── pyproject.toml
├── README.md
├── app/
│   ├── README.md
│   ├── streamlit_app.py
│   ├── assets/circuitsentry_logo.svg
│   └── components/ (about.py, brand.py, config.py, design_tokens.py, model_intelligence.py,
│                    model_loader.py, navigation.py, overview.py, rendering.py, results.py,
│                    styles.py, validation.py)
├── artifacts/
│   └── experiment_runs/        # 61 lightweight JSON/CSV/MD benchmark metadata files (1.15 MB; binaries ignored)
├── configs/experiments/        # 5 frozen YAML experiment specs (0.01 MB)
├── data/
│   ├── README.md
│   ├── manifests/              # visa_pcb_manifest.csv & .json (no raw images)
│   └── splits/                 # Official pcb_1cls.csv & Phase 1C derived split CSVs
├── docs/
│   ├── README.md               # Documentation index
│   ├── PROJECT_CHARTER.md
│   ├── architecture/README.md
│   ├── assets/                 # 6 curated Glacier Blue UI screenshots (3.90 MB)
│   ├── dataset/                # LICENSE-DATASET (CC BY 4.0), VISA_DATASET_CARD.md, Phase 1B/1C figures
│   ├── decisions/ADR-001-EVALUATION-PROTOCOL.md
│   └── reports/                # Phase 0 through Phase 5A reports & diagnostic figures
├── requirements/               # README.md, vision-base.txt, app-ui.txt, windows-py312-cu132.lock.txt
├── scripts/                    # Dataset split, EDA, training, benchmark, and v1.0.0 bundle packager
├── src/circuitsentry/          # Core package + PCBInputValidator + 82 KB train_core domain profiles
└── tests/                      # 49 unit & integration tests (AppTest, engine, validation, split guards)
```

---

## 2. README & Documentation Completion

- **Root `README.md`:** Replaced the Phase 0 scaffolding notice with a complete public README containing the problem statement, 6 real Glacier Blue UI screenshots (`docs/assets/`), supported PCB1–PCB4 table, Mermaid architecture diagram, PatchCore `1%` + `PCBInputValidator` methodology, explicitly labeled historical Phase 3 `final_test` metrics (`Image Macro AUROC 0.96706`, `Pixel Macro AUROC 0.98997`, `AUPRO@0.30 0.91875`, `641` images), technology stack, repository structure, Windows Python 3.12 + CUDA `cu132` installation, local VisA + `package_circuitsentry_v1.py` reproduction steps, `pytest` instructions, VisA `CC BY 4.0` + `ResNet18` attribution, and non-certification prototype disclaimer.
- **Documentation Hub (`docs/README.md`):** Created index linking Project Charter, ADR-001, Dataset Card & License, all Phase 0–5A reports, and `docs/assets/` screenshots.
- **Relative Link Audit:** `14 / 14` links in `README.md` and `32 / 32` links in `docs/README.md` verified valid (`0` broken links).

---

## 3. Security Findings

- **`.gitignore` Coverage:** Verified exclusion of `.venv/` (`4.15 GB`), `.env` / `.env.*`, `data/raw/` (`2.76 GB`), `data/interim/`, `data/processed/`, `data/**/*.{png,jpg,npz,...}`, `artifacts/checkpoints/`, `artifacts/memory_banks/`, `artifacts/predictions/`, `artifacts/heatmaps/`, `artifacts/model_release/` (`123.90 MB`, newly added in Phase 5A), heavy binaries under `artifacts/experiment_runs/` (`~375 MB` of PaDiM/Phase 3 `.npy`/`.npz` maps), `logs/`, `*.log`, `.pytest_cache/`, and `__pycache__/`.
- **Secrets Scan:** `0` secret/API-key/token/private-key patterns detected across all trackable text files.
- **Personal Windows Path Strings (Low-Sensitivity Finding):** Automated scan found **`13` occurrences** of `<PROJECT_ROOT>` / `<USER_HOME>` personal Windows paths inside historical Phase 0 reports (`docs/reports/PHASE_0_ENVIRONMENT_AUDIT.md`, `PHASE_0B1_PYTORCH_FOUNDATION.md`, `PHASE_0B2_VISION_FOUNDATION.md`). Per Phase 5A instructions, historical reports were preserved unmodified; see Section 8 regarding optional pre-push redaction.

---

## 4. Dataset & Model Licensing / Redistribution Findings

| Artifact | Size | Source & License | Redistribution Assessment | Action Taken |
|---|---:|---|---|---|
| Raw VisA Dataset (`data/raw/visa/`) | `2,761.1 MB` | Amazon Science VisA (`CC BY 4.0`) | Raw dataset should not be mirrored in Git repo (size + upstream canonical hosting) | **Excluded** via `.gitignore`; `CC BY 4.0` text & card preserved in `docs/dataset/` |
| `resnet18_imagenet1k_v1.pth` | `44.66 MB` | TorchVision `IMAGENET1K_V1` (ImageNet-1K pretrained) | **Ambiguous for public binary redistribution** under ImageNet-1K Terms of Access; TorchVision fetches weights on demand | **Excluded** via `artifacts/model_release/` in `.gitignore` |
| `pcb1..pcb4/memory_bank.npz` | `79.22 MB` | Derived from VisA `train_core` (`CC BY 4.0`) + ImageNet-1K `ResNet18` features | Derived non-invertible embeddings; large binary footprint (`79.2 MB`) & derived from ImageNet-1K backbone; deterministically reproducible | **Excluded** via `artifacts/model_release/` in `.gitignore`; reproduced locally via `scripts/package_circuitsentry_v1.py` |
| `src/circuitsentry/inference/pcb_domain_profiles.json` | `0.08 MB` | Aggregate `train_core` `512`-D `ResNet18` class-mean prototypes | Non-invertible 4-class summary centroids (`82 KB`), reproducible via `scripts/build_input_validation_profiles.py` | **Included** in `src/` (documented in audit; can be regenerated locally if desired) |
| `docs/dataset/figures/*.png` & `docs/reports/figures/*.png` | `~47.6 MB` | EDA contact sheets (`CC BY 4.0` attributed) & benchmark plots/UI captures | Educational/diagnostic figures (`<= 5.71 MB` each) | **Included** with VisA `CC BY 4.0` attribution |

---

## 5. Screenshot Selection (`docs/assets/`)

Six real, unedited Glacier Blue browser screenshots (captured via Edge CDP against live Streamlit in Phase 4E.1) were curated into `docs/assets/`:

1. `docs/assets/overview_dashboard.png` (`285.7 KB`) — Overview with dark `#0A1F44` sidebar, circuit watermark, live telemetry, and hero CTA.
2. `docs/assets/inspect_upload_zone.png` (`229.9 KB`) — Modern centered drag-and-drop zone and optional local-path loader.
3. `docs/assets/screenshot_rejection_gate.png` (`478.2 KB`) — `PCBInputValidator` blocking an uploaded UI screenshot before PatchCore.
4. `docs/assets/pcb_review_localization.png` (`1,210.7 KB`) — `REVIEW` decision and Inferno localization on anomalous `pcb1/004.JPG`.
5. `docs/assets/pcb_within_threshold.png` (`1,278.2 KB`) — `NO_ALERT_ABOVE_THRESHOLD` decision on normal `pcb1/0011.JPG`.
6. `docs/assets/model_intelligence.png` (`414.6 KB`) — 7-stage PatchCore architecture view.

---

## 6. Files to Include & Exclude

- **Include (`210` files, `~58.3 MB`):** `README.md`, `.gitignore`, `.gitattributes`, `.streamlit/config.toml`, `pyproject.toml`, `src/`, `app/`, `scripts/`, `tests/`, `configs/`, `requirements/`, `data/README.md`, `data/manifests/`, `data/splits/`, `artifacts/experiment_runs/` lightweight metadata (`1.15 MB`), and `docs/`.
- **Exclude (Gitignored, `~7.42 GB`):** `.venv/` (`4.15 GB`), `data/raw/` (`2.76 GB`), `artifacts/experiment_runs/` binary `.npy`/`.npz`/images (`~375 MB`), `artifacts/model_release/` (`123.90 MB`), caches, and logs.

---

## 7. Repository Size & GitHub File-Limit Check

- **Before Phase 5A `.gitignore` Update:** `219` files, `178.40 MB` (`artifacts/model_release/` accounted for `123.90 MB`).
- **After Phase 5A `.gitignore` Update:** **`210` files, `~58.3 MB` total** (`docs/` `51.7 MB`, `data/` metadata `4.74 MB`, `artifacts/` metadata `1.15 MB`, code/tests/scripts/configs `< 0.75 MB`).
- **Individual File Limit Check:** `0` files exceed GitHub's `50 MB` warning or `100 MB` hard cap (largest trackable file: `docs/dataset/figures/phase_1c/near_duplicate_verification.png` at `5.71 MB`; zero `.pth`/`.npz`/`.npy`/raw `.JPG` files tracked).

---

## 8. Remaining Publication Blockers

1. **Repository Source-Code `LICENSE` File Missing:** `docs/dataset/LICENSE-DATASET` covers the VisA dataset (`CC BY 4.0`), but there is currently no root `LICENSE` file specifying the open-source license (e.g., MIT or Apache-2.0) for CircuitSentry AI's Python code. Recommend adding a root `LICENSE` before publishing.
2. **Personal Username Path Strings in `PHASE_0*` Reports (`13` occurrences):** Decide whether to redact `<PROJECT_ROOT>` / `<USER_HOME>` personal Windows paths in `PHASE_0_ENVIRONMENT_AUDIT.md`, `PHASE_0B1_PYTORCH_FOUNDATION.md`, and `PHASE_0B2_VISION_FOUNDATION.md` or publish as-is.
3. **GitHub Remote & Initial Commit:** Repository currently has no commits (`No commits yet`) and no configured Git remote; user authorization is required before staging, committing, or pushing.

---

## 9. Recommended Initial Git Commit Plan (Do Not Run Until Approved)

After adding your chosen root `LICENSE` (and optionally redacting `PHASE_0*` user paths):

```powershell
# 1. Verify no ignored raw datasets, .venv, or model binaries appear in status
git status

# 2. Verify tests pass cleanly before committing
.\.venv\Scripts\python.exe -B -m pytest tests\ -v

# 3. Stage curated public repository files
git add .gitattributes .gitignore .streamlit/ pyproject.toml README.md app/ configs/ data/ docs/ requirements/ scripts/ src/ tests/ artifacts/experiment_runs/

# 4. Inspect staged summary (confirm zero .pth, .npz, .venv, or data/raw files)
git diff --cached --stat

# 5. Create initial commit
git commit -m "Release CircuitSentry AI v1.0.0: PatchCore PCB inspection, input validation & Glacier Blue UI"

# 6. Add your GitHub remote and push main
git remote add origin https://github.com/<your-username>/CircuitSentry_AI.git
git branch -M main
git push -u origin main
```
