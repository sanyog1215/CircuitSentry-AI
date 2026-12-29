# Phase 1B — VisA PCB1–PCB4 Exploratory Data Analysis (EDA)

**Project:** CircuitSentry AI  
**Date:** 2026-12-27  
**Dataset Scope:** Amazon Science VisA — `pcb1`, `pcb2`, `pcb3`, `pcb4` (`4,416` images, `400` multi-class masks)  
**Source Manifest:** `data/manifests/visa_pcb_manifest.csv`  
**EDA Script:** `scripts/eda_visa_pcb.py` (`--seed 42`)

---

## 1. Executive Summary

A comprehensive, read-only exploratory data analysis was completed across all **4,416** images and **400** multi-class segmentation masks of VisA `pcb1`–`pcb4`. Key findings:

- **Visual Domain Structure:** `pcb1` and `pcb2` are the **front** and **back** views of an HC-SR04 ultrasonic sensor PCB (`1404x1070`, dark-gray mat, with **180° orientation flips** across samples); `pcb3` is an IR obstacle sensor PCB (`1562x960`, bright green cutting mat); `pcb4` is a TP4056 Micro-USB charger PCB (`1358x1104`, dark black felt, lowest luminance).
- **Significant Cross-Category Color & Resolution Shift:** Native dimensions (`1404x1070`, `1562x960`, `1358x1104`), RGB means (`R=123.6` in `pcb1` vs. `R=49.1` in `pcb4`, `G=117.5` in `pcb3`), and grayscale luminance (`mean=128.8` in `pcb1` vs. `52.7` in `pcb4`) differ dramatically across categories.
- **Extreme Defect Scale Span:** Anomalous area per image spans over two orders of magnitude — from **`0.0544%`** (`817 px` in `pcb2/058.JPG`, `melt`) up to **`12.73%`** (`191,178 px` in `pcb1/043.JPG`, `missing`), with individual `Scratch` components as small as `12 px` (`12x1 px` bbox) and `pcb4` masks reaching **63 disconnected components** (`078.JPG`) and **3 co-occurring defect classes** (`56/100` `pcb4` anomalies are multi-class).
- **Cross-Split Near-Duplicate Identified:** While byte-exact SHA-256 duplicates are `0`, perceptual + SSIM analysis uncovered a true sequential near-duplicate across splits in `pcb1` (`train/Normal/0188.JPG` vs. `test/Normal/0187.JPG`, `dHash=2, pHash=2, 128x128 SSIM=0.9849, MAD=4.31`), alongside two `train`-internal sequential pairs (`pcb1/0042–0043`, `pcb4/0766–0767`, `SSIM ~ 0.98`). Meanwhile, low `dHash/pHash` alone produced thousands of false positives across distinct aligned PCB captures (`SSIM ~ 0.77–0.88`).
- **Immutability Confirmed:** All `4,416` raw images and `400` raw masks remain byte-identical (`0` SHA-256 changes), and `.venv` dependencies are unchanged.

---

## 2. Dataset Statistics (Per-Category & Combined)

| Category | Total | Normal (`train` / `test`) | Anomaly (`test`) | Width × Height | Aspect Ratio | File Size KB (Min / Med / Max) | Total MB | Color Mode |
|---|---:|---|---:|---|---:|---|---:|---|
| `pcb1` | 1,104 | 1,004 (904 / 100) | 100 | `1404×1070` | `1.3121` | `196.22 / 262.93 / 289.21` | 282.96 | `RGB` |
| `pcb2` | 1,101 | 1,001 (901 / 100) | 100 | `1404×1070` | `1.3121` | `195.28 / 246.47 / 281.45` | 260.89 | `RGB` |
| `pcb3` | 1,106 | 1,006 (905 / 101) | 100 | `1562×960` | `1.6271` | `120.92 / 136.69 / 143.78` | 146.96 | `RGB` |
| `pcb4` | 1,105 | 1,005 (904 / 101) | 100 | `1358×1104` | `1.2301` | `127.61 / 218.07 / 246.33` | 224.01 | `RGB` |
| **Combined** | **4,416** | **4,016 (3,614 / 402)** | **400** | 3 distinct sizes | `1.2301–1.6271` | `120.92 / 227.07 / 289.21` | **914.82** | `RGB` |

### Pooled RGB Channel Moments & Grayscale Luminance / Quality Proxies

| Category | RGB Mean (`[0, 255]`) | RGB Std (`[0, 255]`) | Luminance Mean ± Std | Luminance p05 / p50 / p95 | Contrast (`lum_std` / `p95-p05`) | Laplacian Var (Min / Med / Max) | Laplacian Med (Normal vs. Anomaly) |
|---|---|---|---|---|---|---|---|
| `pcb1` | `[123.56, 130.72, 132.89]` | `[46.92, 44.08, 46.05]` | `128.79 ± 3.23` | `82.80 / 118.08 / 245.46` | `43.50 / 162.66` | `135.12 / 407.79 / 553.64` | `411.30` vs. `331.90` |
| `pcb2` | `[80.65, 91.42, 96.13]` | `[45.30, 40.46, 43.84]` | `88.74 ± 5.13` | `53.98 / 79.12 / 193.71` | `39.87 / 139.74` | `126.82 / 279.46 / 458.03` | `277.20` vs. `289.92` |
| `pcb3` | `[49.99, 117.55, 74.00]` | `[42.75, 31.43, 46.11]` | `92.33 ± 2.41` | `50.40 / 89.50 / 165.08` | `33.05 / 114.68` | `54.64 / 115.66 / 136.50` | `115.82` vs. `113.91` |
| `pcb4` | `[49.08, 53.69, 56.54]` | `[48.71, 47.33, 51.35]` | `52.68 ± 7.41` | `22.28 / 33.51 / 172.03` | `46.38 / 149.74` | `28.29 / 267.74 / 410.51` | `262.69` vs. `291.16` |
| **Combined** | `[75.82, 98.36, 89.89]` | `[55.09, 50.66, 54.91]` | `90.63 ± 27.40` | `52.36 / 80.05 / 194.05` | `40.70 / 141.69` | `28.29 / 266.84 / 553.64` | `265.05` vs. `274.59` |

*(Summary CSV: `artifacts/experiment_runs/phase_1b_eda/category_statistics.csv`)*

---

## 3. Visual Analysis

Generated deterministic contact sheets (`seed=42`) under `docs/dataset/figures/phase_1b/` were directly inspected:
- `pcb_normal_vs_anomaly_overview.png` — Side-by-side normal vs. anomalous boards across all 4 categories.
- `pcb1_defect_examples.png`, `pcb2_defect_examples.png`, `pcb3_defect_examples.png`, `pcb4_defect_examples.png` — Original RGB | Original Multi-Class Mask | Semi-transparent Overlay for each defect ID.
- `pcb_edge_cases.png` — Smallest (`pcb2/058.JPG`), largest (`pcb1/043.JPG`), most fragmented (`pcb4/078.JPG`), and 3-class (`pcb4/000.JPG`) examples.
- `pcb_near_duplicate_candidates.png` — Top cross-split similarity candidates with `3x` amplified pixel differences.
- `pcb_distributions_summary.png` — Boxplot distributions for luminance, Laplacian variance, defect area %, and connected components.

### Key Visual Observations
1. **Board Identity & Orientation Variation:**
   - `pcb1` (HC-SR04 front) and `pcb2` (HC-SR04 back) exhibit **180° rotation flips** across boards (4-pin header pointing UP in some frames and DOWN in others; e.g., `pcb1/0089.JPG` vs. `0777.JPG`, `pcb2/0698.JPG` vs. `0085.JPG`), plus translation/rotation jitter.
   - `pcb3` (IR sensor) maintains a relatively consistent horizontal orientation (pins left, LEDs right) on a bright green cutting mat with minor dust specks occasionally visible on the mat.
   - `pcb4` (TP4056 charger) sits on a dark felt background with moderate translation/rotation jitter and noticeable exposure/brightness variation (`lum_mean` std `7.41`).
2. **Visual Defect Appearance:**
   - `Bent` (`pcb1–pcb3`): Displaced header pins (`pcb1`, `pcb2`) or tilted IR LED (`pcb3`).
   - `Melt` (`pcb1–pcb3`): Small localized burn/solder/flux spots (`pcb2/058.JPG` is tiny on a dark trace).
   - `Scratch` (`pcb1–pcb4`): Thin, high-aspect-ratio linear marks across solder mask or ICs, sometimes subtle against silkscreen text.
   - `Missing` (`pcb1–pcb4`): Large absent components (e.g., missing ultrasonic transducer caps in `pcb1/043.JPG`, missing ICs in `pcb2/044.JPG`) down to tiny missing SMD passives (`pcb3/049.JPG`, `1,104 px`).
   - `pcb4` (`Burnt`, `Damage`, `Extra`, `Wrong Place`, `Dirt`): Frequently co-occurring; `Dirt` manifests as scattered speck clusters across the board (`078.JPG`, 63 components), while `Extra`/`Wrong Place` involve extra solder/components or misplaced parts.

---

## 4. Image-Quality Observations & Proxy Limitations

- **Brightness & Contrast:** `pcb1` is brightest (`lum_mean = 128.79`, `p95 = 245.46` due to specular reflections on silver ultrasonic transducer cans), whereas `pcb4` is darkest (`lum_mean = 52.68`, `p50 = 33.51` dominated by the dark black felt background). `pcb4` also exhibits the largest per-image exposure spread (`lum_mean std = 7.41`).
- **Sharpness / Focus Proxy (`Laplacian Variance`):**
  - `pcb1` median `407.79` vs. `pcb3` median `115.66` (`min=54.64` in `pcb3`, `min=28.29` in `pcb4`).
  - Notice `pcb1` anomalous images have a slightly lower median Laplacian variance (`331.90` vs. `411.30` normal) primarily because missing textured ultrasonic transducer meshes remove high-frequency mesh detail!
- **Explicit Proxy Limitations:**
  - Laplacian variance measures **high-frequency edge energy**, not optical defocus alone: a board on a smooth green mat (`pcb3`) or dark felt (`pcb4`) naturally yields far lower Laplacian variance than a textured gray fabric background (`pcb1`), and JPEG compression/sensor noise also inflate edge energy.
  - Global luminance and contrast are dominated by background area (>65% of pixels in `pcb3`/`pcb4`) and specular highlights. **Boards must never be classified as defective using brightness or sharpness proxies alone.**

---

## 5. Defect Class Distribution & 6. Multi-Class Mask Analysis

*(Full table saved at `artifacts/experiment_runs/phase_1b_eda/defect_mask_statistics.csv`)*

| Category | Defect ID & Name | Affected Images | Non-Zero Pixels | Category Anomaly Pixel Share | Img Area Frac (Min / Med / Max) | Connected Components | Comp BBox W×H (Med / Max) |
|---|---|---:|---:|---:|---|---:|---|
| `pcb1` | `1: Bent` | 15 | 48,531 | `0.0323%` | `0.101% / 0.189% / 0.377%` | 25 | `63×104` / `138×132` |
| `pcb1` | `2: Melt` | 54 | 150,230 | `0.1000%` | `0.005% / 0.168% / 0.522%` | 184 | `15×15` / `235×127` |
| `pcb1` | `3: Scratch` | 21 | 55,873 | `0.0372%` | `0.002% / 0.177% / 0.469%` | 92 | `13×11` / `283×192` |
| `pcb1` | `4: Missing` | 20 | 1,144,280 | `0.7617%` | `0.109% / 2.933% / 12.726%` | 31 | `220×182` / `351×349` |
| `pcb2` | `1: Bent` | 15 | 83,792 | `0.0558%` | `0.123% / 0.293% / 1.456%` | 28 | `51×143` / `158×223` |
| `pcb2` | `2: Melt` | 55 | 193,635 | `0.1289%` | `0.018% / 0.227% / 0.616%` | 137 | `32×33` / `205×162` |
| `pcb2` | `3: Scratch` | 20 | 77,671 | `0.0517%` | `0.0001% / 0.268% / 0.491%` | 72 | `23×43` / `302×162` |
| `pcb2` | `4: Missing` | 19 | 265,418 | `0.1767%` | `0.076% / 0.549% / 3.579%` | 87 | `22×48` / `204×226` |
| `pcb3` | `1: Bent` | 20 | 289,208 | `0.1929%` | `0.182% / 0.495% / 3.284%` | 27 | `157×132` / `249×269` |
| `pcb3` | `2: Melt` | 43 | 156,314 | `0.1042%` | `0.0001% / 0.226% / 0.654%` | 167 | `23×20` / `125×162` |
| `pcb3` | `3: Scratch` | 25 | 70,687 | `0.0471%` | `0.006% / 0.210% / 0.368%` | 56 | `41×32` / `235×245` |
| `pcb3` | `4: Missing` | 20 | 243,763 | `0.1626%` | `0.074% / 0.242% / 3.795%` | 35 | `59×31` / `275×178` |
| `pcb4` | `1: Burnt` | 8 | 49,478 | `0.0330%` | `0.074% / 0.384% / 0.824%` | 9 | `97×87` / `164×156` |
| `pcb4` | `2: Scratch` | 17 | 22,648 | `0.0151%` | `0.0005% / 0.017% / 0.273%` | 62 | `8×6` / `189×211` |
| `pcb4` | `3: Missing` | 33 | 640,867 | `0.4275%` | `0.080% / 0.612% / 3.740%` | 71 | `51×99` / `215×253` |
| `pcb4` | `4: Damage` | 21 | 154,570 | `0.1031%` | `0.049% / 0.414% / 1.519%` | 28 | `89×94` / `234×284` |
| `pcb4` | `5: Extra` | 30 | 165,097 | `0.1101%` | `0.0005% / 0.368% / 0.960%` | 36 | `84×76` / `261×144` |
| `pcb4` | `6: Wrong Place` | 13 | 84,019 | `0.0560%` | `0.015% / 0.393% / 0.839%` | 15 | `65×108` / `105×126` |
| `pcb4` | `7: Dirt` | 42 | 866,586 | `0.5780%` | `0.0006% / 1.431% / 2.614%` | 301 | `12×12` / `196×255` |

*(Image-level counts show how many images contain a given defect ID; pixel-level counts total non-zero pixels for that ID across all 100 anomalous images per category.)*

### Combined Foreground (`mask > 0`) Summary & Notable Edge Cases
- **Combined Foreground Area per Anomalous Image:**
  - `pcb1`: min `0.077%` (`1,150 px`), median `0.198%` (`2,978 px`), max `12.726%` (`191,178 px`); `9` multi-class images (max `3` classes); `58` multi-component images (max `25`).
  - `pcb2`: min `0.054%` (`817 px`), median `0.266%` (`3,990 px`), max `3.579%` (`53,765 px`); `9` multi-class images (max `2`); `70` multi-component images (max `20`).
  - `pcb3`: min `0.074%` (`1,104 px`), median `0.238%` (`3,575 px`), max `3.795%` (`56,911 px`); `7` multi-class images (max `3`); `55` multi-component images (max `31`).
  - `pcb4`: min `0.080%` (`1,204 px`), median `0.930%` (`13,940 px`), max `3.740%` (`56,071 px`); **`56` multi-class images** (including `8` 3-class images); `74` multi-component images (max **`63`**).
- **Notable Cases:**
  - **Very Small Defects:** `pcb2/058.JPG` (`melt`, `817 px`, `0.0544%`, `37×37` bbox); `pcb3/049.JPG` (`missing`, `1,104 px`, `0.0736%`); `pcb4/086.JPG` contains a `12×1 px` (`12 px`) `Scratch` component.
  - **Large Defect Regions:** `pcb1/043.JPG` (`missing`, `191,178 px`, `12.73%`), `pcb1/041.JPG` (`10.32%`), `pcb1/044.JPG` (`7.90%`) — missing circular ultrasonic transducer cans.
  - **Multiple Disconnected Regions:** `pcb4/078.JPG` (`scratch,dirt`, `63` CCs), `pcb4/013.JPG` (`damage,dirt`, `35` CCs), `pcb3/065.JPG` (`melt`, `31` CCs), `pcb4/003.JPG` (`burnt,dirt`, `27` CCs), `pcb1/027.JPG` (`melt`, `25` CCs).
  - **Three-Class Images:** `10` images total (`pcb1/053.JPG`, `pcb3/046.JPG`, and `8` `pcb4` images: `000, 007, 010, 034, 047, 056, 058, 086`).
  - **Elongated / Unusual Geometry:** `pcb4/089.JPG` (`Wrong Place`, `101×7`, aspect `14.43`), `pcb3/079.JPG` (`Scratch`, `49×4`, aspect `12.25`), `pcb4/086.JPG` (`Scratch`, `12×1`, aspect `12.0`).

---

## 7. Near-Duplicate Investigation Findings

We computed 64-bit `dHash` and `pHash` across all within-category pairs (prioritizing `180,200–181,905` `train`-vs-`test` pairs per category), followed by `128×128` grayscale `MAD` and `SSIM` on top hash candidates (`artifacts/experiment_runs/phase_1b_eda/near_duplicate_candidates.csv`):

| Category | Cross-Split Pairs | `dHash <= 5` Count | `pHash <= 5` Count | Top Cross-Split Pair (`train` vs `test`) | `dHash` / `pHash` | `128×128` MAD / SSIM | Assessment |
|---|---:|---:|---:|---|---|---|---:|---|
| `pcb1` | 180,800 | 3,249 | 14,937 | `Normal/0188.JPG` vs `Normal/0187.JPG` | `2` / `2` | `4.31` / **`0.9849`** | **True sequential near-duplicate** |
| `pcb2` | 180,200 | 12,950 | 4,812 | `Normal/0598.JPG` vs `Normal/0751.JPG` | `3` / `2` | `6.91` / `0.7727` | Naturally similar distinct capture (false positive on hash) |
| `pcb3` | 181,905 | 28,001 | 25,447 | `Normal/0267.JPG` vs `Normal/0215.JPG` | `1` / `2` | `5.73` / `0.8843` | Naturally similar distinct capture (false positive on hash) |
| `pcb4` | 181,704 | 980 | 47,368 | `Normal/0351.JPG` vs `Normal/0730.JPG` | `3` / `2` | `5.96` / `0.8117` | Naturally similar distinct capture (false positive on hash) |

- **Within-Split Sequential Near-Duplicates Also Observed:**
  - `pcb1`: `train/Normal/0042.JPG` vs. `train/Normal/0043.JPG` (`dHash=1, pHash=2, MAD=3.57, SSIM=0.9813`).
  - `pcb4`: `train/Normal/0766.JPG` vs. `train/Normal/0767.JPG` (`dHash=2, pHash=0, MAD=3.97, SSIM=0.9798`).
- **Hash Limitation Documented:** Because aligned PCB boards share a rigid global structure, global 8×8 `dHash`/`pHash` suffers severe false-positive crowding (`980` to `47,368` pairs `<= 5` bits per category). Pairing perceptual hashes with `128×128` SSIM + amplified difference visualization reliably isolates true sequential near-duplicates (`SSIM ~ 0.98`) from naturally similar distinct board captures (`SSIM <= 0.88`).
- **Action Taken:** Zero images deleted, moved, or re-split; `pcb1/0187.JPG` flagged for sensitivity reporting per `ADR-001`.

---

## 8. Category-Level Comparison & Architecture Implication

| Dimension | `pcb1` | `pcb2` | `pcb3` | `pcb4` |
|---|---|---|---|---|
| **Physical Board** | HC-SR04 Front | HC-SR04 Back | IR Obstacle Sensor | TP4056 Charger |
| **Native Size** | `1404×1070` | `1404×1070` | `1562×960` | `1358×1104` |
| **Background** | Gray textured mat | Gray textured mat | Green cutting mat | Dark black felt |
| **Pose Variation** | **180° flips** + jitter | **180° flips** + jitter | Mostly horizontal + jitter | Moderate jitter |
| **Dominant Defect** | `Melt` (54), `Missing` (large) | `Melt` (55), `Missing` | `Melt` (43), `Scratch` (25) | `Dirt` (42), `Missing` (33), multi-class (56) |
| **Feature Extraction Challenge** | Transducer glare + 180° flips | Dense SMD pins/ICs + 180° flips | Fine solder/resistor defects | Very low luminance + tiny `Scratch` + 63-CC `Dirt` |

- **Recommended Starting Architecture:** **Independent category-specific models (one model per PCB category: `pcb1`, `pcb2`, `pcb3`, `pcb4`)** remain the recommended starting architecture because each category represents a distinct physical board layout, background, color distribution, and resolution. *(This does not assert that a shared/multi-class model is inferior; any cross-category shared model comparison remains an experimental question if pursued later.)*

---

## 9. Model-Preparation & Preprocessing Implications

1. **Resizing Can Destroy Small Defects:** Downsampling `1404×1070` (`1.50M px`) directly to `224×224` (`50K px`, ~30× pixel reduction) shrinks a `12×1 px` scratch or `15×15 px` melt spot to sub-pixel scale, risking signal loss. Higher resolutions (`384–512+`) or tiling warrant controlled ablation.
2. **Aspect-Ratio Preservation:** Because `pcb3` (`1.63:1`) and `pcb4` (`1.23:1`) differ markedly in aspect ratio, squashing to square `1:1` distorts component geometry; aspect-preserving resize/pad vs. square resize should be evaluated experimentally.
3. **Normalization:** Large luminance (`52.7` vs. `128.8`) and green-channel shifts across categories mean ImageNet RGB normalization vs. per-category standardization or CLAHE/brightness normalization should be tested—especially for `pcb4` dark felt vs. `pcb1` glare—while ensuring defect contrast is not suppressed.
4. **Multi-Scale Features:** Defect sizes span `12 px` (`Scratch`) to `191,178 px` (`Missing`), strongly motivating multi-layer / multi-scale feature extraction rather than single-scale coarse features alone.
5. **Overlapping Patches / Tiling:** Deserves investigation for tiny `Melt`/`Scratch` anomalies (`0.05%` area) that vanish at low global input resolutions.
6. **Class-Specific Feature Extraction:** Justified as the primary starting point given four completely distinct board designs and backgrounds; rotation sensitivity (180° flips in `pcb1`/`pcb2`) also impacts spatial position-dependent methods (e.g., PaDiM vs. translation-invariant patch memory banks).
7. **Decisions Requiring Controlled Experiments (Not Assumed Yet):** Optimal input resolution (`256`, `384`, `512`, or tiled), padding vs. direct resize, orientation alignment/augmentation for `pcb1`/`pcb2`, backbone selection, and classical CV alignment sensitivity.

---

## 10. Dataset Limitations

- No official validation (`val`) split in `1cls.csv`.
- Cross-category resolution and background heterogeneity (`pcb3` green mat, `pcb4` dark felt, `pcb1`/`pcb2` 180° flips).
- Small sample sizes for specific defect subtypes (`pcb4` `Burnt`: `8`; `pcb1`/`pcb2` `Bent`: `15`).
- One cross-split sequential near-duplicate (`pcb1/0187.JPG` vs. `0188.JPG`).
- Mild background mat dust/texture variations in normal frames (e.g., `pcb3`).

---

## 11. Recommended Next Experiments (Pending Approval)

1. Ratify `ADR-001` and generate deterministic `train_core` / `val_normal` split manifest (grouped by sequential near-duplicates).
2. Implement Phase 2 classical CV baselines (e.g., registration/template-difference + SSIM/edge baselines, noting `pcb1`/`pcb2` 180° flips!).
3. Benchmark input resolution (`256` vs. `384`/`512`) and multi-scale feature sensitivity cleanly on locked candidate configurations.

---

## 12. Evaluation Protocol Recommendation

See [ADR-001-EVALUATION-PROTOCOL.md](../decisions/ADR-001-EVALUATION-PROTOCOL.md): preserve `data/splits/pcb_1cls.csv` untouched, split `train` into `train_core` + `val_normal` (grouped by near-duplicates) for development & FPR threshold calibration, evaluate locked models once on official `test` with Image-AUROC, Pixel-AUROC, AUPRO, and `val_normal`-calibrated operating metrics, and report a `pcb1` sensitivity check with/without `0187.JPG`.

---

## 13. Reproducibility Instructions

Re-run the entire EDA deterministically from the project root using the verified `.venv`:

```powershell
.\.venv\Scripts\python.exe -B scripts/eda_visa_pcb.py --seed 42
```

Optional category subset filtering:

```powershell
.\.venv\Scripts\python.exe -B scripts/eda_visa_pcb.py --categories pcb1 pcb4 --seed 42
```

Outputs are written to `artifacts/experiment_runs/phase_1b_eda/` (`eda_summary.json`, `category_statistics.csv`, `defect_mask_statistics.csv`, `near_duplicate_candidates.csv`) and `docs/dataset/figures/phase_1b/`.
