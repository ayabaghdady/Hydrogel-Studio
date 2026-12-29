# Scientific reading order
Stage numbers below describe the workflow. The original filenames retain experiment chronology so replay scripts and saved outputs stay aligned. Counts show code cells with saved execution numbers / total code cells, cells with output, and saved errors. Zero execution numbers means execution is unverified. A saved output does not certify fresh computation. Historical generators can overwrite evidence. Use an isolated copy.
## 01 · Calibration and depth
Check native counts against metadata.

- [01_dataset_exploration_V3](01_dataset_exploration_V3.ipynb) — 4/4 executed, 4 with output, 0 errors
## 02 · Filtering and illumination
Compare weak boundaries and shifts before adopting filters.

- [02_image_preprocessing_V3](02_image_preprocessing_V3.ipynb) — 5/5 executed, 5 with output, 0 errors
## 03 · Sobel
Read gradients as evidence of walls.

- [03_Sobel_segmentation_V3](03_Sobel_segmentation_V3.ipynb) — 6/6 executed, 6 with output, 0 errors
- [03_Sobel_segmentation_V4](03_Sobel_segmentation_V4.ipynb) — 5/5 executed, 5 with output, 0 errors
## 04 · Canny
Check whether hysteresis leaves open boundaries.

- [04_Canny_segmentation_V3](04_Canny_segmentation_V3.ipynb) — 6/6 executed, 6 with output, 0 errors
- [04_Canny_segmentation_V4](04_Canny_segmentation_V4.ipynb) — 5/5 executed, 5 with output, 0 errors
## 05 · Otsu
Inspect polarity and intensity overlap.

- [05_Otsu_segmentation_V3](05_Otsu_segmentation_V3.ipynb) — 6/6 executed, 6 with output, 0 errors
- [05_Otsu_segmentation_V4](05_Otsu_segmentation_V4.ipynb) — 5/5 executed, 5 with output, 0 errors
## 06 · Watershed
Inspect marker splits and touching structures.

- [06_Watershed_segmentation_V3](06_Watershed_segmentation_V3.ipynb) — 7/7 executed, 7 with output, 0 errors
- [06_Watershed_segmentation_V4](06_Watershed_segmentation_V4.ipynb) — 5/5 executed, 5 with output, 0 errors
## 07 · Learning and hybrid methods
Treat unreviewed pixels as unknown.

- [09_Machine_Learning_Pore_Detection](09_Machine_Learning_Pore_Detection.ipynb) — 3/3 executed, 3 with output, 0 errors
- [10_Hybrid_Segmentation_Comparison](10_Hybrid_Segmentation_Comparison.ipynb) — 4/4 executed, 4 with output, 0 errors
- [11_Automated_supervision_development](11_Automated_supervision_development.ipynb) — 3/3 executed, 3 with output, 0 errors
## 08 · Modular production
Read Studio history alongside [the actual Modular implementation](../src/mod_model.py).

- [17_Studio_2D](17_Studio_2D.ipynb) — 5/5 executed, 5 with output, 0 errors
## 09 · Ellipse fitting and section measurements
Compare empirical area with the ellipse approximation.

- [08_Morphometry_PSNR_QC](08_Morphometry_PSNR_QC.ipynb) — 3/3 executed, 3 with output, 0 errors
- [08_Morphometry_PSNR_QC_V4](08_Morphometry_PSNR_QC_V4.ipynb) — 3/3 executed, 3 with output, 0 errors
- [12_Native_stability_and_morphometry](12_Native_stability_and_morphometry.ipynb) — 4/4 executed, 4 with output, 0 errors
- [13_Native_725_and_morphometry](13_Native_725_and_morphometry.ipynb) — 3/3 executed, 3 with output, 0 errors
## 10 · Impulse noise and PSNR
Compare paired draws and separate measurement error from PSNR.

- [14_Stability_noise_and_3D](14_Stability_noise_and_3D.ipynb) — 4/4 executed, 4 with output, 0 errors
## 11 · Validation and invariance
Keep historical protocols separate from definitive scores.

- [07_Segmentation_QC](07_Segmentation_QC.ipynb) — 4/4 executed, 4 with output, 0 errors
- [07_Segmentation_QC_V4](07_Segmentation_QC_V4.ipynb) — 4/4 executed, 4 with output, 0 errors
- [15_Physical03_correction](15_Physical03_correction.ipynb) — 4/4 executed, 4 with output, 0 errors
- [16_Detection_accuracy_and_noise](16_Detection_accuracy_and_noise.ipynb) — 4/4 executed, 4 with output, 0 errors
- [21_Targeted_stability](21_Targeted_stability.ipynb) — 3/3 executed, 3 with output, 0 errors
## 12 · Volumes and section tracks
Distinguish local watershed from the stack graph.

- [18_Studio_3D](18_Studio_3D.ipynb) — 4/4 executed, 4 with output, 0 errors
- [20_Release_networks](20_Release_networks.ipynb) — 3/3 executed, 2 with output, 0 errors
## 13 · Final results
Use the [final index](../docs/RESULTS.md) for subsequent frozen comparisons.

- [19_Release_sections](19_Release_sections.ipynb) — 5/5 executed, 4 with output, 0 errors
