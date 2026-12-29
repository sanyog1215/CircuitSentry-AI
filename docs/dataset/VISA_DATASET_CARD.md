# VisA Dataset Card (PCB1–PCB4 Subset)

## 1. Publisher and Original Source

- **Dataset Name:** Visual Anomaly (VisA)
- **Publisher:** Amazon Science (in collaboration with KAIST researchers)
- **Official Repository:** https://github.com/amazon-science/spot-diff
- **Official Archive:** https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar
- **Official 1-Class Split File:** https://raw.githubusercontent.com/amazon-science/spot-diff/main/split_csv/1cls.csv
- **AWS Open Data Registry:** https://registry.opendata.aws/visa/

## 2. Dataset Purpose

VisA was created as a large-scale industrial visual anomaly detection and pixel-level segmentation benchmark covering complex multi-part objects, multiple instances per view, and aligned industrial parts under realistic imaging conditions.

## 3. Licence & Attribution Requirements

- **Dataset Licence:** **Creative Commons Attribution 4.0 International (CC BY 4.0)** — full official legal text preserved at `docs/dataset/LICENSE-DATASET` (identical SHA-256 to `LICENSE-DATASET` inside `VisA_20220922.tar` and in `amazon-science/spot-diff`).
- **Code Licence (Separate):** The `amazon-science/spot-diff` repository code (e.g., `utils/id2class.py`) is licensed separately under **Apache-2.0**.
- **Licensing Discrepancy Note:** Some secondary/third-party summaries or redistributed mirrors report conflicting or ambiguous dataset licences (e.g., conflating the repository's Apache-2.0 code licence with the dataset or attaching custom non-commercial terms). Per project governance, this acquisition uses **only** the official publisher's **CC BY 4.0** dataset licence.
- **Attribution Requirements:** Under CC BY 4.0, appropriate credit must be given to the authors, a link to the licence provided, and any changes indicated.

## 4. Academic Citation

```bibtex
@article{zou2022spot,
  title={SPot-the-Difference Self-Supervised Pre-training for Anomaly Detection and Segmentation},
  author={Zou, Yang and Jeong, Jongheon and Pemula, Latha and Zhang, Dongqing and Dabeer, Onkar},
  journal={arXiv preprint arXiv:2207.14315},
  year={2022}
}
```

## 5. Full Dataset Scope vs. Selected Subset

- **Full VisA Scope:** 12 object categories totaling **10,821** images (**9,621** normal, **1,200** anomalous) across three domains (complex PCBs, multiple-instance objects, and single-instance objects).
- **Selected Subset for CircuitSentry AI (Phase 1A):** **`pcb1`, `pcb2`, `pcb3`, `pcb4`** only — totaling **4,416** images (**4,016** normal, **400** anomalous) and **400** multi-class pixel-level anomaly masks.
- **Rationale:** `pcb1`–`pcb4` directly represent CircuitSentry AI's industrial Printed Circuit Board visual inspection domain, featuring complex layouts (transistors, capacitors, traces, IC pads) and realistic surface/structural manufacturing defects while excluding unrelated food/consumer subsets (`candle`, `capsules`, `cashew`, `chewinggum`, `fryum`, `macaroni1`, `macaroni2`, `pipe_fryum`).

## 6. Category Descriptions & Defect Taxonomy

Defect pixel IDs in `Data/Masks/Anomaly/*.png` are defined in the official `amazon-science/spot-diff` file `utils/id2class.py`:

### `pcb1`, `pcb2`, `pcb3`
- **Board Complexity:** Dense multi-component PCBs (`pcb1` & `pcb2`: `1404x1070` RGB; `pcb3`: `1562x960` RGB).
- **Counts:**
  - `pcb1`: `1,004` normal, `100` anomalous (`1,104` total)
  - `pcb2`: `1,001` normal, `100` anomalous (`1,101` total)
  - `pcb3`: `1,006` normal, `100` anomalous (`1,106` total)
- **`id2class_map` Pixel IDs:**
  - `0`: `BACKGROUND`
  - `1`: `Bent`
  - `2`: `Melt`
  - `3`: `Scratch`
  - `4`: `Missing`

### `pcb4`
- **Board Complexity:** Distinct PCB layout (`1358x1104` RGB) with expanded defect taxonomy (`1,005` normal, `100` anomalous, `1,105` total).
- **`id2class_map` Pixel IDs:**
  - `0`: `BACKGROUND`
  - `1`: `Burnt`
  - `2`: `Scratch`
  - `3`: `Missing`
  - `4`: `Damage`
  - `5`: `Extra`
  - `6`: `Wrong Place`
  - `7`: `Dirt`

## 7. Annotation Structure & Official Split Protocol

Each extracted category preserves the original immutable VisA hierarchy under `data/raw/visa/extracted/<category>/`:

- `Data/Images/Normal/*.JPG` — Nominal (defect-free) PCB images.
- `Data/Images/Anomaly/*.JPG` — Defective PCB images.
- `Data/Masks/Anomaly/*.png` — Single-channel `uint8` (`mode=L`) multi-class pixel segmentation masks preserving exact defect class IDs (`1..4` for `pcb1–pcb3`, `1..7` for `pcb4`).
- `image_anno.csv` — Raw per-category annotation table (`image`, `label`, `mask`), where `label` records comma-separated fine-grained defect names (e.g., `melt,scratch`, `wrong place,dirt`) or `normal`.

### Official 1-Class Split Protocol (`1cls.csv` / `pcb_1cls.csv`)
- **Columns:** `object`, `split`, `label`, `image`, `mask` (binary `normal` vs. `anomaly` labels).
- **Protocol:** Approximately 90% of normal images per category are assigned to `train` (normal-only, one-class setup), and the remaining ~10% of normal images plus all 100 anomalous images per category are assigned to `test`:
  - `pcb1`: `904` train normal / `100` test normal / `100` test anomaly
  - `pcb2`: `901` train normal / `100` test normal / `100` test anomaly
  - `pcb3`: `905` train normal / `101` test normal / `100` test anomaly
  - `pcb4`: `904` train normal / `101` test normal / `100` test anomaly
  - **Total:** `3,614` train normal / `402` test normal / `400` test anomaly (`4,416` total).
- **Important Note on Binary vs. Multi-Class Masks:** While `prepare_data.py` in `spot-diff` binarizes masks (`0`/`255`) during downstream folder reorganization, the raw source masks in `data/raw/visa/extracted/` remain untouched multi-class ID masks (`0..7`).

## 8. Known Limitations

- **No Official Validation Split:** `1cls.csv` defines only `train` (normal-only) and `test` (normal + anomaly). Any validation/threshold-calibration split must be carefully designed in a later phase without leaking test samples.
- **Varying Native Resolutions Across Categories:** `pcb1`/`pcb2` (`1404x1070`), `pcb3` (`1562x960`), and `pcb4` (`1358x1104`) have different aspect ratios and pixel dimensions.
- **Class Imbalance Within Defect Types:** Within the 100 anomalous samples per category, defect subtypes are unevenly distributed (e.g., `Melt` appears in 54/100 `pcb1` anomalies vs. `Bent` in 15/100; `Burnt` appears in only 8/100 `pcb4` anomalies), and many images contain multiple co-occurring defects.
- **Near-Duplicate / Visual Overlap Not Yet Measured:** Zero byte-exact SHA-256 duplicates exist, but visual similarity across train/test nominal boards has not yet been quantified (planned for Phase 1B EDA).
