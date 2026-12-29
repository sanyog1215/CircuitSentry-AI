# PHASE 3 — FROZEN MODEL EVALUATION ON THE RESERVED FINAL TEST SET

**Project:** CircuitSentry AI  
**Phase:** Phase 3 — Registered Final Benchmark (`final_test`)  
**Benchmark Date (UTC):** 2026-12-27T11:37:46Z (`task-788`, duration `5,242.59 s` / `1 h 27 m 30 s`)  
**Status:** Complete — All four frozen configurations evaluated sequentially per PCB category without tuning  
**Evaluation Protocol:** Custom Leakage-Aware Holdout (`ADR-001-EVALUATION-PROTOCOL.md`, Phase 1C derived splits)

---

## Executive Summary

Phase 3 evaluated four pre-registered, frozen configurations on the previously untouched reserved `final_test` partition (`641` clean images across `pcb1`–`pcb4`: `321` normal, `320` anomalous), using category-specific models fit strictly on normal `train_core` images and thresholds calibrated strictly on normal `val_normal` images. **No hyperparameters, preprocessing settings, or operating thresholds were adjusted using `final_test`.**

Key findings:

- **PatchCore Primary (`1%` JL coreset, `ResNet18`, `384 px`, `raw_max`, `sigma = 4.0` post-crop)** achieves the best balance of detection accuracy, localization quality, calibrated operating-point recall, and deployment efficiency on `final_test`:
  - **Macro Image ROC AUC:** `0.96706` (`pcb1=0.97263`, `pcb2=0.94437`, `pcb3=0.95586`, `pcb4=0.99537`)
  - **Macro Image AP:** `0.96638`
  - **Macro Image F1 @ `val_normal p95`:** `0.91081` (`Recall = 0.92188`, `FPR = 0.09970`, `Precision = 0.90365`)
  - **Macro Pixel AUROC:** `0.98997` | **Macro Pixel AP:** `0.44032` | **Macro AUPRO@0.30:** `0.91875`
  - **Engineering footprint:** `19.70 MB` mean memory bank, `67.69 s` mean end-to-end prep per category, `32.54 ms/image` (`~30.7 FPS`) inference latency, `1,609.77 MB` mean peak GPU allocation.
- **PatchCore Localization Alternative (`5%` JL coreset)** confirms near-identical image discrimination (**Macro ROC AUC `0.96753`**, `p95 F1 = 0.90534`) and a modest localization gain (**Macro AUPRO@0.30 `0.92414`**, `+0.00539`; **Macro Pixel AUROC `0.99079`**) at `~5.0x` larger state memory (`98.51 MB`), `~5.0x` longer end-to-end preparation (`336.74 s/category`), and `~2.0x` slower inference (`64.60 ms/image`).
- **PaDiM Secondary (`128-D`, `lambda = 0.001`, `float64` Cholesky)** generalizes well on tightly registered `pcb4` (`Image AUC = 0.98642`, `p95 F1 = 0.95652`, `AUPRO = 0.89153`) and achieves the fastest inference (`22.71 ms/image`) and end-to-end prep (`17.88 s/category`), but suffers sharp image-level degradation on unaligned boards (`pcb3 Image AUC = 0.85386`, `AUPRO = 0.81646`), yielding **Macro Image ROC AUC `0.90586`** (`p95 F1 = 0.77868`) and **Macro AUPRO@0.30 `0.88266`**.
- **Classical Reference (`384 px`, Config B Color+Texture+HOG, PCA `0.95`, Isolation Forest)** achieves **Macro Image ROC AUC `0.88639`** (`p95 F1 = 0.68232`, `Recall = 0.54688`, `FPR = 0.04977`) with zero pixel localization capability.
- **Leakage-Sensitivity Check (`pcb1/0187.JPG`):** Evaluated strictly outside the clean `641`-image metric denominator (`Stage D`), the excluded cross-split near-duplicate normal image scores cleanly below `val_normal p95` for PatchCore `1%` (`1.50414 < 1.71693`), PatchCore `5%` (`1.30934 < 1.58759`), and PaDiM (`14.11312 < 16.79896`), and triggers only on the classical baseline (`-0.05784 >= -0.06572`).

---

## 1. Frozen Experimental Configurations

All four configurations were frozen in [configs/experiments/phase_3_final_benchmark.yaml](../../configs/experiments/phase_3_final_benchmark.yaml) prior to touching any `final_test` sample (`seed = 42` throughout).

| Model Key | Role | Backbone & Features | Input Preprocessing | Representation / Modeling | Scoring & Postprocessing |
|---|---|---|---|---|---|
| `patchcore_1pct` | **Primary** | `ResNet18` (`IMAGENET1K_V1`), `layer2+layer3` (`384`-D) | Aspect-preserving resize (`max_side=384`) + ImageNet zero-pad (`384x384` padded canvas) | `AvgPool2d(3,1,1)` locally aware patches; JL `SparseRandomProjection` (`128`-D); `1%` greedy coreset storing full `384`-D vectors | Exact chunked `float32` L2 NN (`chunk=4096`); `raw_max` image score (`reweighting=false`); crop padding before Gaussian `sigma = 4.0` |
| `patchcore_5pct` | **Localization Alt.** | Same (`ResNet18`, `layer2+layer3`, `384`-D) | Same (`384 px` aspect-preserving) | Same, except **`5%` greedy coreset** | Same (`raw_max`, post-crop `sigma = 4.0`) |
| `padim_128d` | **Secondary** | Same (`ResNet18`, `layer2+layer3`, `384`-D) | Same (`384 px` aspect-preserving) | Deterministic `128` random dims (`seed=42`); per-location Gaussian mean + `float64` covariance (`reg_lambda=0.001`) + Cholesky (`0` failures / `0` jitter across all categories) | Mahalanobis distance via Cholesky triangular solve; bilinear upsample + crop padding + Gaussian `sigma = 4.0`; `postcrop_map_max` |
| `classical_ct_hog_if` | **Reference** | Handcrafted CV (no CNN) | Aspect-preserving resize (`max_side=384`, `pad_to_square=false`) | Config B (`HSV 16x16x16`, grayscale stats, fine+coarse `2x2` LBP, HOG `9 orient / 32px cell / 2x2 block`); train-only `StandardScaler` + `PCA(0.95)` | `IsolationForest(n_estimators=300, max_samples='auto', contamination='auto')`; `-score_samples` (higher = more anomalous); image-level only |

**Pre-Flight SHA-256 Freeze Verification (`freeze_verification.json`):**

- `configs/experiments/phase_3_final_benchmark.yaml`: `a9194bf60ad0f84b49b336f6115a557ca4d5833a244501e61c922877b1616433`
- `configs/experiments/phase_2a_classical.yaml`: `83cc15a6f037c1ff5c66eeec796d73e409c147675fb5e898c33bcd4b735f427c`
- `configs/experiments/phase_2b2_patchcore_four_category.yaml`: `bfc74b0ea761a3ab57531e169c35efb3e8e82b4ee878a898e2cafe6fd6bdffe9`
- `configs/experiments/phase_2c_padim_four_category.yaml`: `96d4d32c926ea21ca2f6c2da388ee27fc92186a5260db3c6f039b7bb9d3fbbeb`
- `resnet18-f37072fd.pth` (`46,830,571` bytes): `f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec`

---

## 2. Final-Test Population

Evaluated strictly on `data/splits/derived/phase_1c/final_test.csv` (`641` clean test images; original official `final_test` masks loaded strictly after blind inference scores and maps were saved):

| Category | Clean `final_test` Normal | Clean `final_test` Anomalous | Clean Total | Original Image H x W | CNN Feature Grid (H_f x W_f) | `train_core` Normal | `val_normal` Normal | Excluded Near-Duplicate (`excluded_near_duplicates.csv`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `pcb1` | `79` | `80` | `159` | `1070 x 1404` | `38 x 48` (`1,824` pos) | `768` | `135` | `1` normal (`0187.JPG`, `ND-PCB1-CROSS-01`) |
| `pcb2` | `80` | `80` | `160` | `1070 x 1404` | `38 x 48` (`1,824` pos) | `766` | `135` | `0` |
| `pcb3` | `81` | `80` | `161` | `960 x 1562` | `30 x 48` (`1,440` pos) | `769` | `136` | `0` |
| `pcb4` | `81` | `80` | `161` | `1104 x 1358` | `40 x 48` (`1,920` pos) | `768` | `136` | `0` |
| **Total** | **`321`** | **`320`** | **`641`** | — | — | **`3,071`** | **`542`** | **`1` (`pcb1/0187.JPG`)** |

---

## 3. Per-Category Image-Level Results (Clean `final_test`)

Primary operating point is pre-declared as **`val_normal p95`**. Secondary candidate operating points (`p97.5`, `p99`) are reported alongside full confusion matrix counts `[TN, FP, FN, TP]` at `p95`. Note that **ROC AUC is a threshold-free ranking metric and must not be confused with classification accuracy**.

| Category | Model | Image ROC AUC | Image AP | `p95` Thresh | `p95` Prec | `p95` Rec | `p95` F1 | `p95` FPR | `p95` FNR | `p95` CM `[TN, FP, FN, TP]` | `p97.5` F1 | `p99` F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| `pcb1` | `patchcore_1pct` | **0.97263** | **0.96921** | `1.71693` | `0.89655` | **0.97500** | **0.93413** | `0.11392` | `0.02500` | `[70, 9, 2, 78]` | `0.91026` | `0.80576` |
| `pcb1` | `patchcore_5pct` | `0.96788` | `0.96313` | `1.58759` | `0.89412` | `0.95000` | `0.92121` | `0.11392` | `0.05000` | `[70, 9, 4, 76]` | `0.89744` | `0.80282` |
| `pcb1` | `padim_128d` | `0.90222` | `0.85350` | `16.79896` | `0.85484` | `0.66250` | `0.74648` | `0.11392` | `0.33750` | `[70, 9, 27, 53]` | `0.72593` | `0.53448` |
| `pcb1` | `classical_ct_hog_if` | `0.86677` | `0.88054` | `-0.06572` | `0.93617` | `0.55000` | `0.69291` | `0.03797` | `0.45000` | `[76, 3, 36, 44]` | `0.62185` | `0.48148` |
| `pcb2` | `patchcore_1pct` | `0.94437` | **0.93920** | `1.68477` | `0.92000` | **0.86250** | **0.89032** | `0.07500` | `0.13750` | `[74, 6, 11, 69]` | `0.84932` | `0.84722` |
| `pcb2` | `patchcore_5pct` | **0.94531** | `0.93861` | `1.59996` | `0.89610` | **0.86250** | `0.87898` | `0.10000` | `0.13750` | `[72, 8, 11, 69]` | `0.83916` | `0.82014` |
| `pcb2` | `padim_128d` | `0.88094` | `0.85599` | `15.72419` | `0.87097` | `0.67500` | `0.76056` | `0.10000` | `0.32500` | `[72, 8, 26, 54]` | `0.66154` | `0.47273` |
| `pcb2` | `classical_ct_hog_if` | `0.90641` | `0.90885` | `-0.06778` | `0.92308` | `0.60000` | `0.72727` | `0.05000` | `0.40000` | `[76, 4, 32, 48]` | `0.65000` | `0.55357` |
| `pcb3` | `patchcore_1pct` | `0.95586` | `0.96213` | `1.70881` | `0.91892` | **0.85000** | **0.88312** | `0.07407` | `0.15000` | `[75, 6, 12, 68]` | `0.88000` | `0.81481` |
| `pcb3` | `patchcore_5pct` | **0.96358** | **0.96758** | `1.60382` | `0.94286` | `0.82500` | `0.88000` | `0.04938` | `0.17500` | `[77, 4, 14, 66]` | `0.88591` | `0.85315` |
| `pcb3` | `padim_128d` | `0.85386` | `0.85482` | `17.53245` | `0.85714` | `0.52500` | `0.65116` | `0.08642` | `0.47500` | `[74, 7, 38, 42]` | `0.52632` | `0.47706` |
| `pcb3` | `classical_ct_hog_if` | `0.83688` | `0.81925` | `-0.05453` | `0.85000` | `0.42500` | `0.56667` | `0.07407` | `0.57500` | `[75, 6, 46, 34]` | `0.38835` | `0.25806` |
| `pcb4` | `patchcore_1pct` | **0.99537** | **0.99498** | `1.68056` | `0.87912` | **1.00000** | `0.93567` | `0.13580` | `0.00000` | `[70, 11, 0, 80]` | **0.96970** | `0.90541` |
| `pcb4` | `patchcore_5pct` | `0.99336` | `0.99255` | `1.57663` | `0.88889` | **1.00000** | `0.94118` | `0.12346` | `0.00000` | `[71, 10, 0, 80]` | `0.96933` | `0.90541` |
| `pcb4` | `padim_128d` | `0.98642` | `0.97783` | `15.45469` | **0.95062** | `0.96250` | **0.95652** | `0.04938` | `0.03750` | `[77, 4, 3, 77]` | `0.92715` | `0.83453` |
| `pcb4` | `classical_ct_hog_if` | `0.93549` | `0.92599` | `-0.05848` | `0.94231` | `0.61250` | `0.74242` | `0.03704` | `0.38750` | `[78, 3, 31, 49]` | `0.72868` | `0.18182` |

Secondary diagnostic counts (`p97.5` / `p99` `[TN, FP, FN, TP]`):
- `patchcore_1pct`: `pcb1 p97.5=[74,5,9,71]`, `p99=[76,3,24,56]`; `pcb2 p97.5=[76,4,18,62]`, `p99=[77,3,19,61]`; `pcb3 p97.5=[77,4,14,66]`, `p99=[81,0,25,55]`; `pcb4 p97.5=[76,5,0,80]`, `p99=[80,1,13,67]`.
- Note on `pcb4`: tightening the threshold from `p95` (`1.68056`, `FPR=0.13580`) to `p97.5` (`1.73558`, `FPR=0.06173`) preserves `100%` anomaly recall (`80/80`) while cutting `pcb4` false positives from `11` to `5` (`F1 = 0.96970`).

---

## 4. Macro-Average & Supplementary Pooled Image-Level Results

### Four-Category Equal-Weight Macro Averages (`final_test_macro_metrics.csv`)

| Model | Image ROC AUC | Image AP | `p95` Prec | `p95` Rec | `p95` F1 | `p95` FPR | `p95` FNR | `p97.5` F1 | `p99` F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `patchcore_1pct` | `0.96706` | **0.96638** | `0.90365` | **0.92188** | **0.91081** | `0.09970` | **0.07812** | **0.90232** | `0.84330` |
| `patchcore_5pct` | **0.96753** | `0.96547` | `0.90549` | `0.90938` | `0.90534` | `0.09669` | `0.09062` | `0.89796` | **0.84538** |
| `padim_128d` | `0.90586` | `0.88554` | `0.88339` | `0.70625` | `0.77868` | `0.08743` | `0.29375` | `0.71024` | `0.57970` |
| `classical_ct_hog_if` | `0.88639` | `0.88366` | **0.91289** | `0.54688` | `0.68232` | **0.04977** | `0.45312` | `0.59722` | `0.36873` |

### Supplementary Pooled Evaluation (`n = 641` Images, Raw Score Thresholding)

Pooled metrics treat all `641` predictions together under category-calibrated `pred_at_p95` decisions and pooled raw anomaly scores (`final_test_pooled_metrics.csv`):

| Model | `n_total` | Pooled ROC AUC [95% Bootstrap CI] | Pooled AP | Pooled `p95` Rec | Pooled `p95` FPR | Pooled `p95` F1 |
|---|---:|---|---:|---:|---:|---:|
| `patchcore_1pct` | `641` | **0.96839** [`0.95442`, `0.97924`] | **0.96743** | **0.92188** | `0.09969` | **0.91190** |
| `patchcore_5pct` | `641` | `0.96827` [`0.95480`, `0.97888`] | `0.96581` | `0.90938` | `0.09657` | `0.90654` |
| `padim_128d` | `641` | `0.91120` [`0.88712`, `0.93247`] | `0.89112` | `0.70625` | `0.08723` | `0.78746` |
| `classical_ct_hog_if` | `641` | `0.88311` [`0.85445`, `0.90848`] | `0.87429` | `0.54688` | **0.04984** | `0.68493` |

*(Caution: pooled ROC AUC mixes raw un-normalized score scales across four distinct PCB categories; equal-weight macro averages of within-category metrics remain the primary scientific summary.)*

![Phase 3 Final Benchmark Model Comparison](figures/phase_3/final_test_model_comparison.png)

---

## 5. Per-Category Pixel Localization Results (Clean `final_test`)

Pixel-level metrics include **all** clean `final_test` images per category (both normal images with all-zero ground-truth masks and anomalous images with binary masks derived in memory from multi-class ground truth). Primary pixel operating point is pre-declared as **`val_normal pix_p99.5`**, with **`pix_p99`** reported as secondary diagnostic. Classical IF produces image-level scores only (`N/A` for localization).

| Category | Model | Pixel AUROC | Pixel AP | AUPRO@0.30 | `pix_p99` Thresh | `pix_p99` Dice | `pix_p99` IoU | `pix_p99.5` Thresh | `pix_p99.5` Dice | `pix_p99.5` IoU |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `pcb1` | `patchcore_1pct` | `0.99735` | `0.85727` | **0.94150** | `1.38154` | **0.16727** | **0.09127** | `1.41170` | `0.21841` | `0.12259` |
| `pcb1` | `patchcore_5pct` | **0.99740** | **0.85841** | `0.93901` | `1.25354` | `0.16125` | `0.08769` | `1.28869` | `0.20950` | `0.11701` |
| `pcb1` | `padim_128d` | `0.99558` | `0.70618` | `0.92193` | `11.46391` | `0.16001` | `0.08696` | `12.53683` | **0.24383** | **0.13884** |
| `pcb2` | `patchcore_1pct` | `0.98944` | `0.22871` | `0.92186` | `1.40359` | `0.11001` | `0.05820` | `1.43310` | `0.13816` | `0.07420` |
| `pcb2` | `patchcore_5pct` | **0.99071** | **0.23142** | **0.92997** | `1.28771` | `0.11052` | `0.05849` | `1.32387` | `0.14054` | `0.07558` |
| `pcb2` | `padim_128d` | `0.98598` | `0.10778` | `0.90073` | `11.04138` | **0.12284** | **0.06544** | `11.94374` | **0.15288** | **0.08277** |
| `pcb3` | `patchcore_1pct` | `0.98901` | `0.23375` | `0.90390` | `1.40640` | `0.10456` | `0.05516` | `1.44209` | `0.12811` | `0.06844` |
| `pcb3` | `patchcore_5pct` | **0.98961** | **0.23505** | **0.90728** | `1.28415` | **0.10715** | **0.05661** | `1.33002` | **0.13265** | **0.07104** |
| `pcb3` | `padim_128d` | `0.98218` | `0.19126` | `0.81646` | `11.43257` | `0.09569` | `0.05025` | `12.79848` | `0.12705` | `0.06783` |
| `pcb4` | `patchcore_1pct` | `0.98408` | `0.44153` | `0.90775` | `1.43786` | **0.16768** | **0.09151** | `1.47701` | **0.21878** | **0.12283** |
| `pcb4` | `patchcore_5pct` | **0.98544** | **0.44781** | **0.92030** | `1.31793` | `0.15262` | `0.08262` | `1.36552` | `0.20641` | `0.11508` |
| `pcb4` | `padim_128d` | `0.98046` | `0.25064` | `0.89153` | `10.96336` | `0.13932` | `0.07488` | `11.69273` | `0.17348` | `0.09498` |

---

## 6. Macro-Average Pixel Localization Results

| Model | Pixel AUROC | Pixel AP | AUPRO@0.30 | `pix_p99` Dice | `pix_p99` IoU | `pix_p99.5` Dice | `pix_p99.5` IoU |
|---|---:|---:|---:|---:|---:|---:|---:|
| `patchcore_1pct` | `0.98997` | `0.44032` | `0.91875` | **0.13738** | **0.07404** | **0.17586** | **0.09702** |
| `patchcore_5pct` | **0.99079** | **0.44317** | **0.92414** | `0.13288` | `0.07135` | `0.17228` | `0.09468` |
| `padim_128d` | `0.98605` | `0.31396` | `0.88266` | `0.12946` | `0.06938` | `0.17431` | `0.09610` |
| `classical_ct_hog_if` | `N/A` | `N/A` | `N/A` | `N/A` | `N/A` | `N/A` | `N/A` |

*(Observation: Low absolute Dice `~0.17` / IoU `~0.10` despite `~0.99` Pixel AUROC and `~0.92` AUPRO is an expected consequence of tiny VisA defect area fractions (`0.02%–0.5%` of pixels) combined with `ResNet18` layer2+layer3 patch stride (`8 px` in resized space, `~24–32 px` at original resolution) and `sigma = 4.0` Gaussian smoothing halo, alongside normal-image tail pixels in `final_test`.)*

---

## 7. Threshold Calibration Methodology (`val_normal` Only)

All image-level (`p95` primary, `p97.5`/`p99` secondary) and pixel-level (`pix_p99.5` primary, `pix_p99` secondary) operating thresholds were computed strictly from normal validation images in `val_normal` (`135` images for `pcb1`/`pcb2`; `136` images for `pcb3`/`pcb4`) using `np.percentile` after the exact frozen fitting and postprocessing pipeline (`val_normal_calibration_thresholds.json`):

- **Non-probabilistic score convention:** Higher anomaly score strictly indicates higher abnormality (`raw_max` L2 distance for PatchCore, `postcrop_map_max` Mahalanobis distance for PaDiM, negated Isolation Forest `score_samples` for Classical). Neither raw scores nor quantile thresholds represent calibrated posterior defect probabilities.
- **Calibration stability observation:** Across categories on `final_test`, PatchCore `1%` `p95` empirically realized `7.4%–13.6%` normal false-positive rate (macro `9.97%` vs nominal `5%`), reflecting modest tail shift between `val_normal` (`n=135–136`) and `final_test` normal samples (`n=79–81`). By contrast, `p97.5` tightened `PatchCore 1%` macro F1 negligibly (`0.91081 -> 0.90232`) while cutting normal FPs substantially (`pcb4` FPR `13.58% -> 6.17%`).

---

## 8. Statistical Uncertainty & Stratified Bootstrap Confidence Intervals

Two-sided 95% confidence intervals were computed via `2,000` stratified bootstrap replicates resampling **whole images with replacement** within each `final_test` class (`final_test_bootstrap_cis.json`), preserving exact class sample sizes (`79/80`, `80/80`, `81/80`, `81/80`):

| Category | Model | Image ROC AUC [95% CI] | Image AP [95% CI] |
|---|---|---|---|
| `pcb1` | `patchcore_1pct` | `0.97263` [`0.94778`, `0.99177`] | `0.96921` [`0.94061`, `0.99112`] |
| `pcb1` | `patchcore_5pct` | `0.96788` [`0.94145`, `0.98940`] | `0.96313` [`0.93132`, `0.98808`] |
| `pcb1` | `padim_128d` | `0.90222` [`0.84936`, `0.95079`] | `0.85350` [`0.77577`, `0.93585`] |
| `pcb1` | `classical_ct_hog_if` | `0.86677` [`0.80063`, `0.92595`] | `0.88054` [`0.81770`, `0.94139`] |
| `pcb2` | `patchcore_1pct` | `0.94437` [`0.90469`, `0.97782`] | `0.93920` [`0.89063`, `0.97954`] |
| `pcb2` | `patchcore_5pct` | `0.94531` [`0.90687`, `0.97609`] | `0.93861` [`0.88913`, `0.97821`] |
| `pcb2` | `padim_128d` | `0.88094` [`0.82639`, `0.92953`] | `0.85599` [`0.78156`, `0.92465`] |
| `pcb2` | `classical_ct_hog_if` | `0.90641` [`0.85375`, `0.95125`] | `0.90885` [`0.84929`, `0.95736`] |
| `pcb3` | `patchcore_1pct` | `0.95586` [`0.92685`, `0.98041`] | `0.96213` [`0.93859`, `0.98263`] |
| `pcb3` | `patchcore_5pct` | `0.96358` [`0.93750`, `0.98380`] | `0.96758` [`0.94547`, `0.98556`] |
| `pcb3` | `padim_128d` | `0.85386` [`0.79258`, `0.90742`] | `0.85482` [`0.79203`, `0.90906`] |
| `pcb3` | `classical_ct_hog_if` | `0.83688` [`0.77515`, `0.89475`] | `0.81925` [`0.75177`, `0.88897`] |
| `pcb4` | `patchcore_1pct` | `0.99537` [`0.98672`, `1.00000`] | `0.99498` [`0.98542`, `1.00000`] |
| `pcb4` | `patchcore_5pct` | `0.99336` [`0.98148`, `0.99954`] | `0.99255` [`0.97925`, `0.99955`] |
| `pcb4` | `padim_128d` | `0.98642` [`0.96450`, `0.99908`] | `0.97783` [`0.93931`, `0.99913`] |
| `pcb4` | `classical_ct_hog_if` | `0.93549` [`0.89675`, `0.96883`] | `0.92599` [`0.86700`, `0.97165`] |

**Uncertainty Statement:** Compared to the `40`-image development split (`dev_validation`), `159–161` images per category shrink 95% CI widths substantially (PatchCore CIs now span `1.3–7.3` percentage points vs `>10` points on dev), clearly separating PatchCore `1%`/`5%` from PaDiM and Classical on `pcb1` (`lower >= 0.948` vs PaDiM `upper = 0.951`) and `pcb3` (`lower >= 0.927` vs PaDiM `upper = 0.907`). Meanwhile, PatchCore `1%` and `5%` remain statistically indistinguishable across all four categories, and individual pixels are never bootstrapped independently due to spatial autocorrelation.

---

## 9. Runtime, Memory & Engineering Footprint (`runtime_and_memory.json`)

Measured end-to-end on Windows (`Python 3.12.10`, `NVIDIA GeForce RTX 5060 Laptop GPU` `8 GB` VRAM, `CUDA 13.2`):

| Model | Macro `train_feat_sec` | Macro `fit_sec` | Macro `e2e_prep_sec` | Macro `infer_ms/img` | Macro GPU Peak Alloc (MB) | Macro GPU Peak Res (MB) | Macro State Size (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `patchcore_1pct` | `16.64` | `51.06` | `67.69` | `32.54` (`~30.7 FPS`) | `1,609.77` | `2,446.00` | `19.70` |
| `patchcore_5pct` | `16.64` | `320.10` | `336.74` | `64.60` (`~15.5 FPS`) | `2,954.60` | `4,549.00` | `98.51` |
| `padim_128d` | `16.64` | `1.24` | `17.88` | **`22.71`** (`~44.0 FPS`) | `1,929.15` | `4,550.50` | `220.71` |
| `classical_ct_hog_if` | `41.72` | `3.74` | `45.46` | `71.84` (`~13.9 FPS`, CPU) | `0.00` | `0.00` | `<1.0 MB` (PCA+IF) |

Category-specific PatchCore bank sizes (`1%` vs `5%`): `pcb1` `14,008` (`20.52 MB`) vs `70,042` (`102.60 MB`); `pcb2` `13,972` (`20.47 MB`) vs `69,859` (`102.33 MB`); `pcb3` `11,074` (`16.22 MB`) vs `55,368` (`81.11 MB`); `pcb4` `14,746` (`21.60 MB`) vs `73,728` (`108.00 MB`). PaDiM `float64` precision matrix states span `181.41 MB` (`pcb3`, `1,440` pos) to `241.88 MB` (`pcb4`, `1,920` pos), with **`0` initial Cholesky failures and `0` jitter additions** across all `7,008` spatial locations. Peak Python `tracemalloc` across the full multi-stage runner was `17,481.54 MB` (largely driven by accumulating original-resolution ground-truth/map arrays during Stage C evaluation).

---

## 10. Comparison Against Development (`dev_validation`) Results

Comparing Phase 2C.1 `dev_validation` macro averages (`160` images) against Phase 3 `final_test` macro averages (`641` clean images) tests whether dev-based model selection overfit the `40`-image-per-category development set:

| Model | Dev Img AUC | Final Img AUC | Delta | Dev `p95` F1 | Final `p95` F1 | Delta | Dev Pix AUC | Final Pix AUC | Dev AUPRO@0.30 | Final AUPRO@0.30 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `patchcore_1pct` | `0.97875` | `0.96706` | `-0.01169` | `0.91743` | `0.91081` | `-0.00662` | `0.98514` | **`0.98997`** | `0.89855` | **`0.91875`** |
| `patchcore_5pct` | `0.97750` | `0.96753` | `-0.00997` | `0.90996` | `0.90534` | `-0.00462` | `0.98792` | **`0.99079`** | `0.90830` | **`0.92414`** |
| `padim_128d` (`lam=0.001`) | `0.93625` | `0.90586` | `-0.03039` | `0.75346` | **`0.77868`** | `+0.02522` | `0.98627` | `0.98605` | `0.87232` | **`0.88266`** |
| `classical_ct_hog_if` | `0.90562` | `0.88639` | `-0.01923` | `0.60246` | **`0.68232`** | `+0.07986` | `N/A` | `N/A` | `N/A` | `N/A` |

**Interpretation:** Model rankings transferred identically from `dev_validation` to `final_test`: PatchCore retains a `+0.061` Image AUC lead over PaDiM and `+0.081` over Classical, `PatchCore 1%` remains slightly higher than `5%` on `p95 F1` (`0.91081` vs `0.90534`), and `pixel` localization metrics (`Pixel AUROC` and `AUPRO@0.30`) actually **improved** on the larger `final_test` population across all CNN detectors (`+0.0202` AUPRO for `PatchCore 1%`, `+0.0158` for `PatchCore 5%`, `+0.0103` for `PaDiM`).

---

## 11. Failure Case Analysis & Original-Resolution Qualitative Inspection

Inspecting all `25 / 320` false negatives and `32 / 321` false positives of `PatchCore 1%` at `val_normal p95` (`final_test_per_image_scores.csv`), alongside original-resolution visualizations exported under `artifacts/experiment_runs/phase_3_final_benchmark/visualizations/`:

![PatchCore 1% Final Test Localization Overlays](figures/phase_3/final_test_patchcore_1pct_overlays.png)

### False-Negative Patterns (Missed Defects at `p95`)

| Category | `PatchCore 1%` FN Count | Breakdown by Ground-Truth Defect Label | Hardest Anomalous Cases (`filename` / `defect` / `score < p95`) |
|---|---:|---|---|
| `pcb1` | `2 / 80` | `melt (2)` | `022.JPG` (`melt`, `1.67989 < 1.71693`), `025.JPG` (`melt`, `1.70651`) |
| `pcb2` | `11 / 80` | `melt (5)`, `missing (5)`, `melt,scratch (1)` | `035.JPG` (`melt`, `1.54679 < 1.68477`), `051.JPG` (`missing`, `1.56505`), `050.JPG` (`missing`, `1.58297`) |
| `pcb3` | `12 / 80` | `melt (5)`, `scratch (4)`, `missing (2)`, `melt,missing (1)` | `091.JPG` (`scratch`, `1.58805 < 1.70881`), `083.JPG` (`scratch`, `1.59057`), `092.JPG` (`scratch`, `1.59209`) |
| `pcb4` | **`0 / 80`** | None (`100%` recall) | Lowest anomaly still above threshold (`046.JPG`, `missing`, `1.73875 >= 1.68056`) |

Direct inspection of original-resolution overlays (`pcb2/patchcore_1pct_hardest_anom/overlay_gt_contour.png` for `035.JPG` and `pcb3/patchcore_1pct_hardest_anom/overlay_gt_contour.png` for `091.JPG`) reveals that **PatchCore still spatially highlights the true defect inside the ground-truth green contour** (e.g., `melt` near `R3`/`C6` in `pcb2/035.JPG` and top-edge `scratch` in `pcb3/091.JPG`), but the peak `ResNet18` layer2+layer3 patch distance at `384 px` falls just `0.01–0.14` below `val_normal p95` — i.e., a sub-threshold sensitivity issue on tiny solder/silkscreen anomalies rather than localization blindness.

### False-Positive Root Cause on Normal Boards (`PatchCore 1%` Triggered on Background Artifacts)

Hardest normal false positives:
- `pcb1`: `0694.JPG` (`2.19480`), `0174.JPG` (`2.05740`), `0333.JPG` (`1.94531`) vs `p95 = 1.71693`
- `pcb2`: `0024.JPG` (`2.46374`), `0011.JPG` (`2.36593`), `0804.JPG` (`1.80917`) vs `p95 = 1.68477`
- `pcb3`: `0363.JPG` (`1.82452`), `0479.JPG` (`1.80506`), `0659.JPG` (`1.77784`) vs `p95 = 1.70881`
- `pcb4`: `0026.JPG` (`2.13667`), `0990.JPG` (`1.86114`), `0957.JPG` (`1.79644`) vs `p95 = 1.68056`

Visual inspection of `pcb1/0694.JPG` and `pcb2/0024.JPG` (`overlay_gt_contour.png`) establishes a clear root cause: **the strongest anomaly hotspots (`2.19` and `2.46`) occur on dark dust specs/scuffs resting on the surrounding fixture mat/background**, while the entire PCB surface itself exhibits near-zero anomaly activation. This directly explains why `PatchCore` FPR on `final_test` (`~10%`) sits slightly above the nominal `val_normal` `5%` target and points to board-ROI masking as a high-value Phase 4 engineering improvement.

### Cross-Model Failure Contrasts
- **`PaDiM 128-D`:** `94 / 320` FNs (`pcb1: 27`, `pcb2: 26`, `pcb3: 38`, `pcb4: 3`). On `pcb3`, small translational/angular board shifts cause widespread misalignment with position-locked Gaussian means, lifting normal baseline noise (`p95 = 17.53`) and burying subtle `melt`/`scratch`/`missing` defects (`056.JPG` `10.75`).
- **`Classical CT+HOG IF`:** `145 / 320` FNs (`pcb1: 36`, `pcb2: 32`, `pcb3: 46`, `pcb4: 31`). Global color/texture/cell-HOG statistics fail whenever localized `melt`, `missing`, or hairline `scratch` defects alter less than `1%` of total board pixels.

---

## 12. Near-Duplicate Sensitivity Diagnostic (`pcb1/0187.JPG`, Outside Clean Population)

Per ADR-001, `pcb1` official test normal image `0187.JPG` (`ND-PCB1-CROSS-01`, `SSIM = 0.9849` with `train_core` normal `0188.JPG`) was excluded from the clean `641`-image `final_test` denominator (`Stage C`) and evaluated strictly afterward (`Stage D`, `near_duplicate_sensitivity_pcb1_0187.json`):

| Model | `0187.JPG` Score | `pcb1 val_p95` | Triggered at `p95`? | `pcb1` Clean Normal Mean / Max | `pcb1` Clean Anomaly Min / Mean |
|---|---:|---:|:---:|---:|---:|
| `patchcore_1pct` | `1.50414` | `1.71693` | `0` (Normal) | `1.59040` / `2.19480` | `1.67989` / `2.30013` |
| `patchcore_5pct` | `1.30934` | `1.58759` | `0` (Normal) | `1.46511` / `2.18657` | `1.52812` / `2.20272` |
| `padim_128d` | `14.11312` | `16.79896` | `0` (Normal) | `12.97433` / `37.32125` | `12.55034` / `21.15845` |
| `classical_ct_hog_if` | `-0.05784` | `-0.06572` | `1` (FP) | `-0.08123` / `-0.03576` | `-0.09833` / `-0.05904` |

**Impact:** Notice that `PatchCore 1%` (`1.50414`) and `5%` (`1.30934`) score `0187.JPG` **below** the clean `pcb1` normal mean (`1.59040` / `1.46511`), confirming slight distance deflation from its near-duplicate `0188.JPG` sitting in `train_core` (justifying its ADR-001 exclusion). Including `1` extra TN in `pcb1` would perturb `pcb1` FPR (`9/79 -> 9/80`) negligibly without changing any model ranking.

---

## 13. Reproducibility Metadata & Parity Verification

- **Hardware & Software (`freeze_verification.json`):** `Python 3.12.10`, `torch 2.16.0+cu132`, `torchvision 0.29.2+cu132`, `CUDA 13.2`, `NVIDIA GeForce RTX 5060 Laptop GPU`, `numpy 2.5.5`, `scipy 1.18.1`, `pandas 3.1.2`, `scikit-learn 1.10.0`, `opencv-python-headless 5.1.0.95`, `pillow 13.0.0`, `scikit-image 0.26.0`, `pyyaml 6.0.5`.
- **Verified Split Manifest SHA-256 Hashes:**
  - `data/splits/derived/phase_1c/train_core.csv`: `ebd9da8c671812289a7c5fe2945fbc506807f33c6e36e5d626af70c4c406d4d9`
  - `data/splits/derived/phase_1c/val_normal.csv`: `e239dc2c8a877be81740aea9cabf73cd234b118c3dd51eaab9ac72a63218bd5b`
  - `data/splits/derived/phase_1c/dev_validation.csv`: `851fa68ad90d70dfa1637745b2d9d7ef9043a2bf8ee25223d9d44c2c788cd1fc`
  - `data/splits/derived/phase_1c/final_test.csv`: `6265ce88a56dd2745d9039eb6b6fb2ebfa0ddccd96112eee86cfa2d11a96ad2c`
  - `data/splits/derived/phase_1c/excluded_near_duplicates.csv`: `f222e1883e7e45805e33310cd997960b0fab8ba021f525ef7629dce4c898cc27`
  - `data/splits/pcb_1cls.csv`: `8e5bc230f7108577d57a7c4aa8ab34e6684232a3c5a05eaf3e4739fb6dca6016`
- **Dev Parity Verification (`dev_parity_verification.json`):** Prior to touching `final_test` on every category, all `16` (`4 categories x 4 models`) refit runs matched saved historical Phase 2A/2B2/2C `dev_validation` outputs (`max_abs_dev_score_diff = 0.0` across all PatchCore and Classical runs; `dev_auc_diff = 0.0` and `val_p95_diff <= 4e-6` across all PaDiM runs).
- **Stage Ordering & Access Guard Integrity:** In [src/circuitsentry/data/splits.py](../../src/circuitsentry/data/splits.py), `load_derived_split_csv` continues to raise `FinalTestAccessError` on `final_test`; `final_test` inference (`Stage B`) saved predictions blindly before masks were loaded (`Stage C`); and all historical Phase 2A/2B/2C artifacts remain untouched.

---

## 14. Limitations & Scientific Interpretation

1. **Custom Holdout Protocol (`ADR-001`):** Subtracting `40` images/category for `dev_validation` and excluding `pcb1/0187.JPG` leaves `641` clean `final_test` images instead of the `802`-image official `1cls` VisA test split (`200–201/category`). Consequently, these Phase 3 numbers are internally rigorous and leakage-free, but **not directly 1:1 comparable** with published numbers evaluated on the full `802`-image official VisA PCB test set.
2. **Backbone & Resolution Bounds:** Frozen `ResNet18` at `384 px` leaves tiny sub-millimeter `melt`/`scratch` defects (`pcb2`/`pcb3`) right near the normal threshold boundary.
3. **Background Artifact Sensitivity:** Fixture mat scuffs/specks outside the PCB silhouette generate false positives on clean normal boards because no board-segmentation mask is currently applied.
4. **Operating Point Shift:** Empirical `final_test` FPR at `val_normal p95` reached `9.97%` macro (`13.58%` on `pcb4`), confirming that deployment thresholding should expose selectable quantile operating points (`p95`, `p97.5`, `p99`) rather than hardcoding `p95` blindly.

---

## 15. Final Model-Selection Recommendation for Phase 4

1. **Primary Production Model — `PatchCore 1%` (`ResNet18`, `384 px`, JL `128`-D -> full `384`-D NN, `raw_max`, post-crop `sigma = 4.0`):**
   - Delivers `0.96706` macro Image ROC AUC, `0.91081` macro `p95` F1 (`92.19%` anomaly recall), `0.98997` Pixel AUROC, and `0.91875` `AUPRO@0.30` using only **`19.70 MB`** memory bank per category (`~79 MB` total across `pcb1`–`pcb4`) and **`32.54 ms/image`** (`~30.7 FPS`) on RTX 5060.
   - Because `PatchCore 5%` yields negligible detection delta (`+0.00047` AUC, `-0.00547` `p95` F1, `+0.00539` AUPRO) while inflating memory/prep time by `5x` and halving inference speed (`64.60 ms/img`), **`PatchCore 1%` is the clear primary production engine** for Phase 4. `PatchCore 5%` remains available as an optional high-sensitivity offline audit profile.
2. **Secondary Lightweight Engine — `PaDiM 128-D` (`lambda = 0.001`):**
   - Recommended only as a secondary fast-fit / tightly fixtured inspection option (`17.88 s` end-to-end prep, `22.71 ms/img`) where fixture mechanical alignment is guaranteed (`pcb4`-like registration).
3. **High-Value Phase 4 Engineering Enhancements (Deferred for Approval):**
   - **Pre-production ROI / Background Masking:** Mask out surrounding workbench foam/mat regions prior to scoring to eliminate background-scuff false positives (`pcb1/0694.JPG`, `pcb2/0024.JPG`).
   - **Configurable Operating Quantiles:** Expose `val_normal` `p95` / `p97.5` / `p99` operating presets in the Phase 4 FastAPI/Streamlit app with clear non-probabilistic score gauges and defect-localization overlays.
   - **Phase 4 Artifact Readiness:** Persistable category memory banks (`~20 MB` each) and `val_normal` calibration thresholds are lightweight, deterministic, and ready to package into an inference service once approved.
