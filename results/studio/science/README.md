# Studio 2D screen

Keep modular_audit as the reference method. None of these methods has independent biological confirmation. No 725-plane promotion.

## Study design

The earlier final_detection holdout is retired to training for this optional ML model. Never score it as an independent test again. Fifteen old scenes with clean, 5% and 20% corruption supplied 468 measurable candidates, 442 with at least 0.5 IoU against a generator target. No sparse annotations, unknown pixels or predicted native targets were used. Class-balanced logistic regression (SciPy L-BFGS, L2 penalty 1, unpenalized intercept) used calibrated relative area, aspect, circularity, fit residual and loop count. The latter was constant. This candidate score is uncalibrated. Below 0.5 a candidate becomes unresolved. Rejection can improve precision but cannot recover missed candidates. These features can penalize genuine irregularity. The screen required no large neural-network runtime or additional packages.

The supported variant changes only enclosed sub-resolution islands with a single enclosing parent, no nearby Sobel response above global Otsu and no Canny support. One pixel dilation tests adjacent support. No opening is closed on purpose. The frozen modular distance maxima, saddle logic and measurement checks remain. This is a limited ablation. It cannot solve truncated or missing structures. The model and evaluation script hashes were fixed before testing.

Five new draws from final_hold.simulate using seed base 273815 and contrast stratum 1 give 55 object targets with shared simulation assumptions, texture sources and configurations. These are geometry holdouts only. They are neither new specimens nor representative of the complete contrast range. Five 320 px native development crops center on the median-area baseline candidate. Cropping changes topology, especially for AF555. The clean Modular reference has only four measurable sections across all five crops. Both C2bis and C3 have zero and logistic has only one across all fields. Do not rank native methods by those pooled crop scores. full.csv uses paired full fields at 0/5/10% as the more meaningful stability comparison.

## Outcomes

|Blind 2D clean synthetic|TP|FP|FN|F1|IoU|Mean area error|
|---|---:|---:|---:|---:|---:|---:|
|Modular|46|12|9|81.42%|76.34%|16.77%|
|Supported|46|11|9|82.14%|76.42%|15.81%|
|Logistic|44|0|11|88.89%|76.51%|17.41%|

Logistic improves clean pooled F1 over Modular by 7.47 percentage points (9.18% relative) but loses two true targets and worsens mean area error. At 5%, Supported loses 0.75 points F1 against Modular. Logistic keeps 88.89% but mean area error is 17.36% against 13.34% for Modular. Native full Brightfield candidate loss from 143 to 32 at baseline is a severe transfer warning. Retain neither change by default. Genuine C3 separation, translation robustness and weak boundaries remain unresolved.

## Reading the files

trials.csv contains all 630 records. native=True indicates comparison with that method's clean auto result. False uses generated truth. One random draw per case and rate is shared across methods/filters. Raw has no impulse prefilter, median uses 3x3 and auto is blind. All retain backend smoothing. PSNR uses the central slice against untouched native input and its metadata peak. Measurement errors are absolute relative changes in scene summaries. Undefined comparisons stay missing. Objects use one-to-one matching at 0.5 IoU and sensitivity at 0.3/0.7. Splits and merges require overlap covering 10% of the smaller object. summary.csv pools object counts and averages defined IoUs. dispersion.csv shows case-wise variability and actual valid counts, not independent specimen intervals. crossings.csv records the earliest observed exceedance over increasing noise, including already excessive clean errors, undefined series and subsequent recoveries. No interpolated critical dB. noise.png and generated.png display aggregate plots and mask overlays.

Run studio/science_train.py, studio/science_eval.py, studio/science_full.py and studio/science_report.py in order with the project interpreter from root. Use a copy for replay. science_eval reuses per-case caches and checks frozen hashes. Remove only generated studio/science outputs in the replay copy to recompute from scratch. Minor numeric differences in fitting can occur across runs.

## Full native development fields

|Method|Clean count|5% F1|5% mask IoU|5% count error|10% F1|10% mask IoU|10% count error|
|---|---:|---:|---:|---:|---:|---:|---:|
|Modular|364|88.91%|99.52%|7.71%|87.24%|98.03%|11.80%|
|Supported|352|89.22%|99.52%|8.17%|87.42%|98.04%|12.19%|
|Logistic|130|89.96%|96.35%|9.16%|85.27%|88.64%|16.59%|

Rows are self-stability means over defined fields, with pooled clean counts. Supported fills 7,954 pixels on clean fields and modestly improves matched stability but worsens count drift. Logistic discards most clean candidates. The slight 5% F1 advantage does not support improved transfer.
