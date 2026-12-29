# From calibrated counts to provisional pore measurements

Read alongside the [results index](RESULTS.md). All numbers below refer to archived runs. No parameters were recalibrated for distribution.

## 1 · Acquisition

[Phase 1 acquisition records](../results/phase1_v3/exploration/acquisition.csv) come from native CZI metadata. src/phase1_v3.py reads count planes. [Depth profiles](../results/phase1_v3/exploration/planes.csv) describe extrema, percentiles and saturation. XY sampling is square. The voxel pitch is a sampling interval, not resolving power.

|Key|Modality|X × Y × Z|XY µm|Z µm|Peak DN|
|---|---|---|---:|---:|---:|
|C1_Bright|Widefield transmitted|2464 × 2056 × 1|1.095238|—|4095|
|C1_DsRed|Widefield fluorescence|2464 × 2056 × 1|1.095238|—|4095|
|C2_AF555|Confocal|2048 × 2048 × 197|0.311963|0.62|65535|
|C2bis_AF555|Confocal|2048 × 2048 × 144|0.311963|2.95|65535|
|C3_AF555|Confocal|2048 × 2048 × 382|0.155981|0.34|65535|

Both C1 channels share one acquisition. They are dependent observations with different polarity. A 16-bit container can carry 12 significant bits. Brightfield spans 380–4095 DN with 1.09% at saturation. JPEG projections discard quantitative depth information.

## 2 · Preprocessing

[Filter trials](../results/phase1_v3/preprocessing/filters.csv) compare native counts, illumination adjustment, local equalization and spatial filters using measured noise, shift, clipping and width change. Convert physical Gaussian scale to pixels by dividing by pitch. A bilateral kernel weights both distance and normalized intensity difference. On Brightfield, CLAHE grid 4 changed the image to 22.77 dB relative to native, versus 38.89 dB for P10 additive correction. Neither number measures pore recovery. [Filter panel](../results/phase1_v3/preprocessing/C1_Bright_z0_filters.png).

Production uses blind suppression of impulse corruption. src/mod_model.py guard checks surrounding non-rail evidence and preserves coherent saturation. No injected rate or clean target is supplied to detection.

## 3–6 · Independent baselines

src/auto_methods.py implements the comparative paths. Per-field dimensionless factors f and neck parameters are stored in results/auto01/*_0_lock.json. In the [DsRed lock](../results/auto01/C1_DsRed_0_lock.json) Sobel f=1 and 97.86% open fraction illustrate why strong edges can coexist with zero eligible objects. Studio converts inferred walls into candidate regions and screens measurement eligibility. These scores evaluate reconstructed sections.

|Method|Operation and failure mode|DsRed Z0 measured|Synthetic F1|Synthetic IoU|
|---|---|---:|---:|---:|
|Sobel|Gradient magnitude and retained peaks. Gaps connect to the frame.|0|65.51%|89.64%|
|Canny|Strong edges recruit connected weak peaks by hysteresis. Texture can produce false walls.|1|65.05%|88.35%|
|Otsu|Maximize between-class variance on relative intensities. Illumination shifts the partition.|46|64.83%|81.68%|
|Watershed|Flood a distance landscape from markers. Extra peaks split bodies.|115|85.02%|73.66%|
|Modular|Separate evidence, splitting and measurement|51|88.68%|81.41%|

Counts use [definitive coverage](../results/studio/definitive/coverage.csv). Scores use [unseen_scores](../results/studio/definitive/unseen_scores.csv), ALL, auto, rate 0. Higher pixel overlap can coexist with poor separation.

## 7 · Learning

src/active_forest.py and src/auto_methods.py use sparse semantic evidence and comparative learned routes. Review strokes do not describe exhaustive instances. The frozen RF and hybrid achieved 23.94% and 19.85% F1 under the same synthetic condition. studio/def_net.py used synthetic patches, 60 training fields and 15 development fields, 1,800 steps and a 0.5 output cut. Conv and ConvWS scored 53.87% and 62.82%. Scores are uncalibrated. No native generalization advantage sufficient to replace Modular was established.

## 8 · Modular production

studio/interface.py calls studio/backend.py. src/mod_model.py weights adjacent AF555 counts by Gaussian axial distance in µm and compares a robust threshold with Otsu. The alternative relative route reverses Brightfield polarity. Frame contact is retained. Physical distance peaks must persist at smoothing scales s and 2s. Saddle depth and ridge evidence constrain watershed separation. These are contextual 2D sections even when adjacent slices support the signal.

At C2 Z112 the native route used 685.22 DN and produced 26 regions, 8 eligible sections and 13 partial structures. [Recorded decision](../results/studio/release/C2_AF555/section112.json). The [policy](../results/studio/definitive/policy.txt) requires a replacement to protect region overlap, geometry, native stability and prior gates. Modular stays the default under that policy. Its synthetic F1 and IoU fall short of the 90% and 85% targets. AF555-only ablations cannot be ranked as five-channel winners.

## 9 · Contours and morphometry

studio/production.py writes the release and studio/archive.py decodes layers. Use key, zero-based z and ID together. Area equals pixel count × dx × dy. Use the actual boundary for perimeter and circularity 4πA/P². Ellipse center and semi-axes a,b are in µm, orientation in degrees, ellipse area πab, aspect a/b and eccentricity √(1−b²/a²). Inspect radial_rms and loops before interpreting a fit. The ellipse is a descriptor. [DsRed ID 16](../results/studio/release/C1_DsRed/objects0.csv) has 5,230 pixels, 6,273.63 µm² empirical area and 6,573.06 µm² ellipse area. Density divides eligible count by field area in mm². Occupancy divides measured area by field area.

## 10 · Noise and PSNR

studio/def_compare.py and studio/def_tables.py pair methods on one clean input and two common seeded draws per positive impulse rate. Raw disables blind filtering. Auto applies it. PSNR = 10 log10(peak²/MSE) in dB. At 1, 5, 10, 20, 30 and 50% noise pooled native auto F1 against each method's own clean output was respectively 98.99, 98.43, 97.09, 94.94, 93.69 and 91.19% for Modular. At 10% raw it was 56.68%. [Noise plot](../results/studio/definitive/native_noise.png).

Critical error is the first tested absolute relative deviation above 10% per metric, scene and draw. A zero denominator gives no ordinary relative estimate. [Native crossings](../results/studio/definitive/native_crossings.csv) show count crossings in 6 of 10 auto draws, median input 16.08 dB among crossings. Missing crossings, clean failures and reversals preclude a universal PSNR cutoff.

## 11 · Validation

One-to-one matches require IoU ≥0.5. Sensitivity at 0.3 and 0.7 is in the image tables. Split and merge diagnostics use 10% of the smaller object's area. Pooled clean unseen Modular TP/FP/FN were 141/12/24, giving precision 92.16%, recall 85.45% and F1 = 2TP/(2TP+FP+FN). IoU pools intersections over unions. Empty versus empty is undefined. Boundary F1 uses measurable region edges. [Translation diagnostic](../results/studio/definitive/translation.csv) averaged 99.44% F1 over 15 Modular rows on reflected domains. This separate test cannot replace the original [transformation tests](../results/modular_audit/transforms.csv). Native stability, sparse review agreement and synthetic truth answer different questions.

## 12 · Volumes and tracks

studio/stack_release.py and studio/stack_view.py distinguish full stack connectivity from local 3D watershed and section associations. Volume is voxel count × dx × dy × dz. [Volume records](../results/studio/release/volumes.csv) report 52,790 / 78,089 / 284,036 components for C2 / C2bis / C3, including unresolved structures. Branch hypotheses number 90 / 94 / 2,421. Truncation and the coarse C2bis Z pitch limit interpretation. Tracks associate observed sections and cannot establish continuous biological channels.

## 13 · Final release

[Modular coverage](../results/studio/definitive/coverage.csv), per-plane means rounded below. Five C2bis planes had zero measured sections. Neither modality agreement nor stability establishes biological accuracy.

|Field|Measured sections|Mean occupancy|Mean sections/mm²|
|---|---:|---:|---:|
|C1 Brightfield|143|26.08%|23.53|
|C1 DsRed|51|16.70%|8.39|
|C2|3,341|13.87%|41.55|
|C2bis|1,261|15.82%|21.45|
|C3|7,522|22.40%|192.96|
