# Data Directory Guide

This directory stores local dataset assets, intermediate artifacts, and deterministic split/manifest definitions for **CircuitSentry AI**.

## Folder Responsibilities

- **`raw/`**: Original, unmodified source datasets (e.g., `raw/visa/`).
- **`interim/`**: Temporary or partially transformed data generated during inspection, validation, or format standardization.
- **`processed/`**: Cleaned, resized, aligned, or preprocessed tensors/images ready for feature extraction or model evaluation.
- **`splits/`**: Deterministic, versionable split definitions (e.g., CSV/JSON files mapping sample IDs to train, validation, and test partitions without data leakage).
- **`manifests/`**: Lightweight dataset index files recording sample IDs, relative paths, checksums, labels, and metadata.

## Data Immutability & Version Control Policy

1. **Original datasets must remain strictly immutable.** Never edit, overwrite, rename, or delete files inside `data/raw/` during preprocessing or experiments. All transformations must write outputs to `data/interim/` or `data/processed/`.
2. **Raw, interim, and processed image/mask datasets must NOT be committed to Git.** They are excluded via `.gitignore` to keep the repository lightweight, fast, and compliant with storage/licensing constraints.
3. Only lightweight, non-sensitive metadata files (such as `data/README.md`, split definitions in `data/splits/`, and verified manifests in `data/manifests/`) may be tracked in version control when appropriate.
