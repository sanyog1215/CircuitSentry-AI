# Phase 1A — VisA Dataset Acquisition, Integrity & Initial Quality Audit

**Project:** CircuitSentry AI  
**Audit Date:** 2026-12-27  
**Scope:** Amazon Science VisA dataset — **`pcb1`, `pcb2`, `pcb3`, `pcb4`** only  
**Dataset Readiness Classification:** **READY (Verified & Clean for Phase 1B EDA)**

---

## 1. Acquisition Process & Integrity Verification

### Preflight Checks (Task A)
- Verified project root exists and `data/raw/visa/` had no prior archive or extracted dataset.
- Verified `C:` free disk space prior to download: `327.48 GB` (`NTFS`, `552.81 GB` total).
- Confirmed `.gitignore` rule (`data/raw/`) ignores both `data/raw/visa/archive/VisA_20220922.tar` and extracted files under `data/raw/visa/extracted/`.
- Executed HTTP `HEAD` against `https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar`:
  - **HTTP Status:** `200 OK`
  - **Content-Length:** `1,929,840,640` bytes (`~1.80 GiB` / `1.93 GB`)
  - **Content-Type:** `application/x-tar`
  - **Last-Modified:** `Thu, 22 Sep 2022 19:23:39 GMT`
  - **Accept-Ranges:** `bytes`
  - **S3 ETag:** `"05c830591a1172938cb714895c9e0cfb-113"` *(multipart ETag; not treated as a whole-file MD5 checksum)*

### Archive & Metadata Download (Tasks B & D)

| Artifact | Source URL | Local Path | Size (Bytes) | Local SHA-256 |
|---|---|---|---:|---|
| Official VisA Tar Archive | `https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar` | `data/raw/visa/archive/VisA_20220922.tar` | `1,929,840,640` | `2eb8690c803ab37de0324772964100169ec8ba1fa3f7e94291c9ca673f40f362` |
| Official 1-Class Split CSV | `https://raw.githubusercontent.com/amazon-science/spot-diff/main/split_csv/1cls.csv` | `data/splits/source/1cls.csv` | `660,329` | `a48557e6033318cb...` *(exact match to tar `split_csv/1cls.csv`)* |
| Official Dataset Licence | `https://raw.githubusercontent.com/amazon-science/spot-diff/main/LICENSE-DATASET` | `docs/dataset/LICENSE-DATASET` | `18,656` | `9e5f1b3c610b9c2d...` *(exact match to tar `LICENSE-DATASET`)* |

- **Download Resilience Note:** The initial stream encountered a TCP reset (`curl 56`) at `320,058,540` bytes and transient DNS drops during resumption; HTTP `Range` (`206 Partial Content`) resumption completed the remaining `1,449,778,088` bytes cleanly to the exact `1,929,840,640`-byte `Content-Length`.
- **Tar Archive Inspection:** Inspected all `12,122` tar members prior to extraction; **0** unsafe paths (no absolute paths, no `..` traversal) and **0** symlinks/hardlinks/special devices.
- **Selective Extraction (Task C):** Extracted **only** `pcb1`, `pcb2`, `pcb3`, and `pcb4` (`28` directories, `4,820` files, `960,432,308` bytes = `~915.9 MiB`) into `data/raw/visa/extracted/`. The other 8 categories were not extracted.

---

## 2. Expected vs. Actual Counts & Storage Impact

| Category | Expected Normal | Actual Normal | Expected Anomaly | Actual Anomaly | Expected Total | Actual Total | Valid Masks | `image_anno.csv` Rows |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `pcb1` | 1,004 | **1,004** | 100 | **100** | 1,104 | **1,104** | **100** | 1,104 |
| `pcb2` | 1,001 | **1,001** | 100 | **100** | 1,101 | **1,101** | **100** | 1,101 |
| `pcb3` | 1,006 | **1,006** | 100 | **100** | 1,106 | **1,106** | **100** | 1,106 |
| `pcb4` | 1,005 | **1,005** | 100 | **100** | 1,105 | **1,105** | **100** | 1,105 |
| **Total** | **4,016** | **4,016** | **400** | **400** | **4,416** | **4,416** | **400** | **4,416** |

- **Storage Impact:** `VisA_20220922.tar` (`~1.80 GiB`) + extracted `pcb1`–`pcb4` (`~0.89 GiB` raw bytes) + metadata/manifests (`~2.2 MiB`) = `~2.7 GiB` total disk footprint.

---

## 3. Official Split vs. Raw Annotation CSV Comparison & Verification

### Schema Distinction (Must Not Be Confused)
1. **`<category>/image_anno.csv`** (Raw per-category annotation table):
   - Columns: `image, label, mask`
   - Contains **fine-grained, comma-separated defect labels** (e.g., `melt`, `melt,scratch`, `wrong place,dirt`, or `normal`) for all samples in that category. Contains **no** train/test split column.
2. **`data/splits/source/1cls.csv` & `data/splits/pcb_1cls.csv`** (Official 1-class benchmark split):
   - Columns: `object, split, label, image, mask`
   - `1cls.csv` contains `10,821` rows across all 12 categories; filtered cleanly without modification to `pcb_1cls.csv` with **`4,416`** rows (`pcb1`–`pcb4`).
   - Uses **binary** `label` (`normal` vs. `anomaly`) and assigns `split` (`train` vs. `test`).

### Split Verification Results (`pcb_1cls.csv`)

| Category | `train` Normal | `train` Anomaly | `test` Normal | `test` Anomaly | Total |
|---|---:|---:|---:|---:|---:|
| `pcb1` | 904 | 0 | 100 | 100 | 1,104 |
| `pcb2` | 901 | 0 | 100 | 100 | 1,101 |
| `pcb3` | 905 | 0 | 101 | 100 | 1,106 |
| `pcb4` | 904 | 0 | 101 | 100 | 1,105 |
| **Total** | **3,614** | **0** | **402** | **400** | **4,416** |

- **All training samples normal:** Verified (`train_non_normal_count = 0`).
- **All test sets contain both normal and anomalous samples:** Verified (`402` normal, `400` anomaly).
- **Missing split image or mask references:** `0` missing images, `0` missing masks.
- **Multi-split overlap / duplicate split rows:** `0` duplicate image rows, `0` images appearing in both `train` and `test`.
- **100% coverage:** Every extracted image (`4,416/4,416`) is accounted for in `pcb_1cls.csv`, and binary labels/mask paths match `image_anno.csv` with zero discrepancies.

---

## 4. Quality, Integrity, Dimension & Mask Audit Findings

### Confirmed Findings (Verified Across All 4,416 Images & 400 Masks)

| Category | Extension | Dimensions (`W x H`) | Color Mode | EXIF Rotations | Corrupt Images | Image Size Range (Bytes) | Total Image Bytes |
|---|---|---|---:|---:|---:|---|---:|
| `pcb1` | `.JPG` (`1,104`) | `1404x1070` (`1,104`) | `RGB` (`1,104`) | `0` | `0` | `200,927 – 296,156` | `296,703,568` |
| `pcb2` | `.JPG` (`1,101`) | `1404x1070` (`1,101`) | `RGB` (`1,101`) | `0` | `0` | `199,962 – 288,203` | `273,566,678` |
| `pcb3` | `.JPG` (`1,106`) | `1562x960` (`1,106`) | `RGB` (`1,106`) | `0` | `0` | `123,824 – 147,229` | `154,096,011` |
| `pcb4` | `.JPG` (`1,105`) | `1358x1104` (`1,105`) | `RGB` (`1,105`) | `0` | `0` | `130,669 – 252,242` | `234,896,460` |

- **Image Readability & Integrity:** All `4,416` `.JPG` images passed `PIL.Image.verify()` and full decode (`im.load()`); `0` corrupt or unreadable files; `0` non-default EXIF orientation flags.
- **Exact Duplicate Check (SHA-256):** `0` duplicate image hashes within any category and `0` duplicates across categories.
- **Annotation Completeness:** `0` missing annotations, `0` missing image references, `0` duplicate rows in `image_anno.csv`, `0` unexpected label tokens.
- **Pixel-Mask Integrity (`400` Masks):**
  - All `400` masks are `uint8`, Pillow mode `L` (2D single-channel), readable, non-empty, and match their paired source image `(W, H)` dimensions 100% (`0` mismatches).
  - Original multi-class pixel IDs preserved (`[0, 1, 2, 3, 4]` for `pcb1`–`pcb3`; `[0, 1, 2, 3, 4, 5, 6, 7]` for `pcb4`).
  - **Defect-ID Consistency (`utils/id2class.py` Cross-Check):** **0 mismatches** across all `400` masks — the set of non-zero pixel IDs inside every mask matches the comma-separated defect names in `image_anno.csv` 100% (`anno_defect_counts == mask_pixel_defect_counts` in every category).

### Defect Subtype Occurrences (Multi-Label Counts Across 100 Anomalous Images / Category)
- **`pcb1`:** `Melt` (54), `Scratch` (21), `Missing` (20), `Bent` (15)
- **`pcb2`:** `Melt` (55), `Scratch` (20), `Missing` (19), `Bent` (15)
- **`pcb3`:** `Melt` (43), `Scratch` (25), `Missing` (20), `Bent` (20)
- **`pcb4`:** `Dirt` (42), `Missing` (33), `Extra` (30), `Damage` (21), `Scratch` (17), `Wrong Place` (13), `Burnt` (8)

*(Totals per category exceed 100 because individual anomalous boards frequently exhibit multiple defect types.)*

### Suspected Anomalies & Unresolved / Deferred Items
1. **Cross-Category Resolution Heterogeneity (*Confirmed*):** `pcb1`/`pcb2` (`1404x1070`), `pcb3` (`1562x960`), and `pcb4` (`1358x1104`) have three different native resolutions/aspect ratios. Downstream preprocessing (Phase 1B/2) must handle aspect ratio and spatial scale explicitly per category or via aspect-preserving resize/tiling.
2. **Perceptual / Near-Duplicate Visual Similarity (*Unresolved — Deferred to Phase 1B*):** SHA-256 confirmed zero byte-identical files, but visual near-duplicates (e.g., nearly identical camera captures of the same board in `train` and `test`) require perceptual hashing or embedding similarity checks during Phase 1B EDA.
3. **No Official Validation Split (*Confirmed Design Constraint*):** `1cls.csv` has only `train` (normal) and `test` (normal + anomaly). Threshold calibration/validation splits must be defined cleanly later without touching `test`.
4. **Anomaly Class Imbalance (*Confirmed*):** Overall normal:anomaly ratio is ~10:1 (`4,016:400`), and specific defect subtypes such as `pcb4` `Burnt` (`8` images) have very small sample counts.

---

## 5. Manifests & Documentation Generated

- `data/splits/source/1cls.csv` — Exact untouched official split file (`10,821` rows).
- `data/splits/pcb_1cls.csv` — Filtered PCB1–PCB4 official split (`4,416` rows).
- `data/manifests/visa_pcb_manifest.csv` — Machine-readable CSV manifest (`4,416` rows, relative project paths, image dimensions, mode, byte sizes, SHA-256, labels, and splits).
- `data/manifests/visa_pcb_manifest.json` — Structured JSON manifest with dataset summary, `id2class_map`, per-category statistics, and `4,416` records.
- `docs/dataset/LICENSE-DATASET` — Exact official CC BY 4.0 dataset licence text.
- `docs/dataset/VISA_DATASET_CARD.md` — Dataset card covering provenance, licensing clarification, citation, taxonomy, and limitations.

---

## 6. Final Readiness Classification

### **READY (Phase 1A Complete — Ready for Phase 1B Approval)**

- Official VisA archive (`1,929,840,640` bytes, SHA-256 verified), selective extraction (`pcb1`–`pcb4` only, `4,416` images, `400` multi-class masks), official splits, manifests, licence, and dataset card are complete, immutable, and Git-ignored where appropriate.
- **Next Step:** Await ChatGPT review and explicit approval before beginning **Phase 1B (Exploratory Data Analysis)**.
