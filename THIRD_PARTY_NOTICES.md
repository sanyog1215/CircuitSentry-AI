# Third-Party Notices and Licensing Boundaries

This document clarifies the licensing and provenance boundaries for **CircuitSentry AI** so that original project source code, external datasets, pretrained model weights, derived artifacts, and third-party software dependencies are clearly separated. No statements below constitute legal advice or extend permissions beyond each upstream owner's published terms.

---

## 1. Project-Authored Source Code

Original project-authored source code, configuration templates, tests, and original engineering documentation (such as files under `src/circuitsentry/`, `app/`, `scripts/`, `tests/`, `configs/`, `README.md`, and project-authored reports) are licensed under the root **MIT License** ([LICENSE](LICENSE)), except where third-party notices or derived dataset figures apply.

The root MIT License applies solely to original CircuitSentry AI material that the project owner has the right to license. It does **not** override, modify, or relicense third-party software, external dataset terms, or pretrained model-weight terms.

---

## 2. VisA Dataset

This project uses the **Visual Anomaly (VisA)** dataset (`pcb1`, `pcb2`, `pcb3`, and `pcb4`), published by Amazon Science:

- **Citation:** Zou, Y., Jeong, J., Pemula, L., Zhang, D., & Dabeer, O. (2022). *SPot-the-Difference Self-Supervised Pre-training for Anomaly Detection and Segmentation*. arXiv:2207.14315.
- **License:** Creative Commons Attribution 4.0 International (**CC BY 4.0**). The dataset license text is preserved in [docs/dataset/LICENSE-DATASET](docs/dataset/LICENSE-DATASET), and dataset metadata and attribution notes are recorded in [docs/dataset/VISA_DATASET_CARD.md](docs/dataset/VISA_DATASET_CARD.md).
- **Exclusion from Repository:** Raw VisA dataset images and ground-truth segmentation masks are **not** included in this repository (`data/raw/` is excluded via `.gitignore`).
- **User Responsibility:** Users must obtain the VisA dataset directly from its authorized upstream source ([amazon-science/spot-diff](https://github.com/amazon-science/spot-diff) / AWS Open Data) and independently comply with CC BY 4.0 attribution and all applicable dataset terms. Exploratory contact sheets under `docs/dataset/figures/` contain VisA sample thumbnails and remain subject to VisA CC BY 4.0 attribution.

---

## 3. ImageNet / TorchVision Pretrained Weights

This project uses TorchVision's `ResNet18` pretrained weights (`ResNet18_Weights.IMAGENET1K_V1`, `resnet18-f37072fd.pth`) for feature extraction and local CPU domain prototype comparison.

- **Exclusion from Repository:** Pretrained weight binaries (`.pth`) are **not** redistributed in this repository.
- **User Responsibility:** Users must obtain these weights from an authorized source (for example, via PyTorch/TorchVision's official download mechanism) and independently comply with the applicable **ImageNet** Terms of Access and **TorchVision** license and usage terms.
- **No MIT Coverage:** The root MIT License does **not** cover, grant, or imply redistribution or commercial rights for ImageNet-1K pretrained weights.

---

## 4. Derived Model Artifacts

The packaged inference bundle (`artifacts/model_release/`), including the per-category PatchCore memory banks (`pcb1`–`pcb4` `memory_bank.npz`), bundled weights, and release manifests, is **excluded** from the public repository via `.gitignore`.

- **Provenance:** These artifacts are derived from pretrained ImageNet-1K `ResNet18` features and VisA training images. They are excluded because public redistribution permissions for the combined derived artifacts have not been established.
- **Local Reproduction:** Users reproducing the inspection pipeline must generate these artifacts locally (for example, using `scripts/package_circuitsentry_v1.py`) only after independently obtaining the VisA dataset and pretrained weights under their applicable permissions.
- **Input-Validation Domain Prototypes:** `src/circuitsentry/inference/pcb_domain_profiles.json` (`~82 KB`) stores aggregate category-level `512`-D `ResNet18` mean statistics derived from `train_core` (reproducible locally via `scripts/build_input_validation_profiles.py`). It contains no raw images or pixel reconstructions and remains subject to the upstream provenance terms of its underlying dataset and backbone.

---

## 5. Third-Party Software

CircuitSentry AI depends on third-party Python packages and tools—including PyTorch, TorchVision, NumPy, SciPy, scikit-learn, scikit-image, OpenCV (`opencv-python-headless`), Pillow, PyYAML, Streamlit, and pytest—as well as optional system fonts/tools referenced in runtime configuration.

- All third-party packages and components remain subject to their respective upstream licenses and copyright notices.
- Refer to `pyproject.toml`, the dependency declarations and lockfile under `requirements/` (`vision-base.txt`, `app-ui.txt`, `windows-py312-cu132.lock.txt`), and installed package metadata (`*.dist-info/METADATA`, `*.dist-info/LICENSE*`, or `pip show <package>`) for exact license details.
- Project MIT licensing does **not** relicense any third-party dependency.
