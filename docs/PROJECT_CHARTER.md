# Project Charter — CircuitSentry AI

## 1. Business Problem

In electronics manufacturing, Printed Circuit Board (PCB) defects—such as missing components, solder bridges, lifted leads, scratches, and surface contamination—directly impact product yield, warranty costs, and hardware reliability. Traditional manual inspection is slow and inconsistent at scale, while rule-based Automated Optical Inspection (AOI) systems often suffer from high false-positive rates under minor lighting or alignment shifts and require costly re-tuning for new board revisions. Furthermore, acquiring balanced, pixel-annotated datasets covering every possible defect mode is rarely feasible in production environments.

## 2. Project Objective

Build **CircuitSentry AI**, an end-to-end, reproducible industrial PCB visual inspection and defect localization system capable of:

- Detecting anomalous vs. nominal PCB samples at the image/board level.
- Localizing suspected defect regions at the pixel/patch level via interpretable anomaly heatmaps.
- Establishing rigorous, leakage-free evaluation benchmarks across classical computer vision baselines and deep anomaly detection methods.

## 3. Target Users

- **Quality Assurance & Manufacturing Engineers:** Reviewing flagged PCB inspections, localization heatmaps, and pass/fail thresholds.
- **ML / Computer Vision Engineers:** Developing, benchmarking, and auditing feature extraction, anomaly scoring, and calibration pipelines.
- **Operations & Reliability Leads:** Tracking inspection precision/recall trade-offs, false-alarm rates, and model generalization across board variants.

## 4. Functional Scope

Planned functional capabilities include:

- Deterministic dataset ingestion, validation, manifest generation, and leakage-free train/validation/test splitting.
- Standardized image preprocessing and inspection-ready normalization pipelines.
- Classical computer vision baseline inspection methods for comparative benchmarking.
- Deep anomaly detection and pixel-level localization workflows trained primarily on nominal samples.
- Comprehensive image-level and pixel-level evaluation reporting (e.g., AUROC, AUPRO, F1-max, false-positive rate at fixed recall).
- Reproducible inference pipeline producing anomaly scores, binary decisions, and visual defect heatmaps.

## 5. Technical Scope

- **Codebase Architecture:** Python (`>= 3.12`) `src/`-layout package (`circuitsentry`) organized into modular domains (`data`, `preprocessing`, `feature_extraction`, `anomaly_detection`, `evaluation`, `inference`, `utils`).
- **Configuration & Reproducibility:** Versioned configuration files under `configs/`, deterministic data manifests under `data/manifests/`, and explicit split definitions under `data/splits/`.
- **Testing & Quality Assurance:** Unit, integration, and fixture-backed tests under `tests/` managed via `pytest`.
- **Artifact & Data Governance:** Clear separation between version-controlled source/configs/docs and Git-ignored raw datasets, checkpoints, memory banks, and heavy outputs.

## 6. Proposed AI Approach

CircuitSentry AI will follow a progressive, evidence-driven modeling strategy:

1. **Classical CV Baselines:** Establish interpretable image-processing and structural comparison baselines to quantify problem difficulty and failure modes.
2. **Unsupervised / One-Class Deep Anomaly Detection:** Evaluate pre-trained visual backbone representations combined with distribution-modeling or memory-bank anomaly scoring trained on nominal PCB images.
   - **PatchCore** and **PaDiM** are **proposed candidate approaches** to be evaluated during controlled experimentation. Neither approach has been implemented, benchmarked, or selected yet.
3. **Generalization & Calibration:** Assess robustness to domain shifts, lighting/alignment perturbations, and threshold calibration before selecting a final architecture.

## 7. Success Criteria

- **Reproducibility:** Clean, deterministic data splits and repeatable experiment runs tracked via configs and manifests.
- **Baseline Benchmarking:** Clear quantitative comparison between classical CV baselines and candidate deep anomaly detection approaches.
- **Detection & Localization Performance:** Strong image-level defect detection and pixel-level localization accuracy measured on held-out test splits (exact target thresholds to be ratified after Phase 1 data audit).
- **Engineering Rigor:** Modular, tested `src/circuitsentry` package with zero data leakage and clean separation between code, configs, and artifacts.

## 8. Non-Goals

- Real-time PLC/conveyor hardware integration or physical camera driver development in initial phases.
- Training large-scale supervised multi-class defect detectors requiring thousands of pixel-labeled defective boards.
- Premature cloud deployment, multi-tenant SaaS infrastructure, or production database provisioning during early research and benchmarking phases.
- Uncontrolled ad-hoc experimentation without documented baselines and evaluation metrics.

## 9. Known Assumptions and Unresolved Decisions

### Known Assumptions
- Initial benchmarking will leverage public industrial anomaly detection data (e.g., VisA PCB subsets) while keeping raw data immutable and outside version control.
- Nominal (defect-free) PCB images represent the primary training distribution; defective samples with masks are reserved for validation/calibration and held-out evaluation.

### Unresolved Decisions
- Exact selection and pinning of core ML/CV dependency versions (to be resolved in Phase 0).
- Final choice of backbone architecture, patch size, and anomaly scoring candidate (PatchCore, PaDiM, or alternatives) pending Phase 2–3 benchmark results.
- Specific calibration metric and operational false-positive vs. miss-rate operating point.
- Target UI/serving interface design for `app/` (CLI, API, or interactive inspection dashboard) pending core model validation.
