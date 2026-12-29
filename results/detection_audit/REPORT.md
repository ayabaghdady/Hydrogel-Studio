# Detection audit | frozen methods

[Visual atlas](index.html) · [Clean comparison](clean.csv) · [Noise](noise.csv) · [Per-channel results](by_channel.csv) · [All scores](scores.csv) · [Executed notebook](../../notebooks/16_Detection_accuracy_and_noise.ipynb)

**Watershed led clean synthetic instance detection. Otsu led region overlap. Independent native accuracy is unknown.** These conclusions apply to the existing implementations and these scenes. No new model training or segmentation tuning occurred.

## Ground truth and design

Fifteen 384 × 384 test-only simulations contain 135 complete objects and 15 frame-cut examples. Each has one circle, ellipse, elongated section, irregular section and small circle plus a touching pair and a linked pair. The two linked lobes count as separate instances by construction. The connecting strip is assigned at its midpoint. This convention tests splitting and does not resolve biological network identity. The target excludes the truncated object and exterior. Predicted positive pixels there contribute to false area and are also reported as partial_included and exterior_included. No native pixels are labeled this way.

The three scenes per modality share a layout. Orientation, dimensions, texture phase and wall-to-matrix balance change. A weaker boundary sector is prescribed. For each configuration, the first listed native Z supplies measured lower and upper intensity quantiles, actual field drift and clipped high-frequency residuals. C1 uses the 10th and 90th percentiles and reverses Brightfield polarity. AF uses the 35th and 98th. The rim profile, background and blur use the project scales. Neighboring synthetic sections shift laterally in proportion to Z pitch. They test adjacent-plane support, not volumetric accuracy. Shape sizes, weak sector, wall mixture and shifts are simulation assumptions. They do not reproduce the population size distribution or optical PSF. There is one noise draw per rate per scene. Treat comparisons as descriptive and correlated. Historical calibration controls were excluded. The generator was never used to adjust the detectors.

Each case directory contains case.npz with input stack, masks, partial and exterior indicators, seed and calibration. Synthetic folders add binary.png, instances.png, truth_geometry.csv and shapes.csv. Exact sampled masks define the target. Geometry is measured on the digital contours with the same estimator as predictions, so this measures segmentation-induced errors and does not independently validate the ellipse estimator. [Manifest and PSNR verification](manifest.csv)

## Matching and error conventions

All methods receive the same images. Classical and RF methods use locked auto01 settings and their existing closed-region reconstruction and minimum footprint. RF is the saved supervised forest. Semi2 is the stored second pseudo-label round. Hybrid combines the stored balanced forest with local contrast. Physical02 and 03 use their own eligibility rules. Some methods use surrounding Z and others only the center. This compares complete operating pipelines, not identical post-processing. Raw Sobel/Canny edge maps are evaluated separately in detector_f1. For the other methods that column duplicates reconstructed boundary F1.

At instance IoU ≥ 0.50, maximum-cardinality bipartite assignment breaks ties by largest summed IoU. Each object can match once. Unmatched predictions are FP and unmatched targets FN. Precision = TP/(TP+FP), recall = TP/(TP+FN), F1 = 2TP/(2TP+FP+FN). Object summaries pool counts. Pixel IoU and Dice average per-image ratios. Boundary F1 uses symmetric nearest-contour precision and recall at one channel sigma in µm and the exterior boundary of the binary target, including internal holes. A split is a target intersecting multiple predictions, each overlap covering at least 10% of the smaller object. A merge reverses that relation. Split/merge diagnostics can coincide with a TP. Empty pairs have undefined overlap. A single empty set gives zero overlap. Undefined ratios are blank. Raw0 is the clean stability reference even for median0.

|Clean method|TP|FP|FN|Precision|Recall|Object F1|IoU|Dice|Region boundary F1|Splits / merges|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|Watershed|108|53|27|.671|.800|.730|.764|.851|.420|6 / 1|
|Otsu|70|33|65|.680|.519|.588|.892|.938|.681|0 / 30|
|Sobel|66|65|69|.504|.489|.496|.715|.822|.516|0 / 24|
|Canny|68|81|67|.456|.504|.479|.733|.836|.520|0 / 26|
|Physical03|41|22|94|.651|.304|.414|.600|.680|.459|0 / 20|
|Physical02|29|17|106|.630|.215|.320|.378|.435|.322|0 / 14|
|Hybrid|30|137|105|.180|.222|.199|.370|.527|.030|7 / 12|
|Semi2|41|245|94|.143|.304|.195|.421|.583|.012|6 / 13|
|RF|39|247|96|.136|.289|.185|.413|.577|.012|8 / 16|

Direct edge F1 was .604 for Sobel and .584 for Canny. At matching cutoffs .30 / .50 / .70, Watershed F1 was .770 / .730 / .689 and Otsu .807 / .588 / .571. The ranking depends on how accurately instances must coincide. Clean F1 leaders per profile were Watershed for Brightfield (.923), DsRed (.667), C2 (.746) and C2bis (.902), and Otsu for C3 (.653). Each profile has only 27 targets. [Recall by shape](shape_recall.csv)

## Geometry and noise

Mean absolute percentage errors over clean matched pairs only are in [matched_summary.csv](matched_summary.csv). Watershed on 108 matches gave 11.09% area, 5.59% perimeter, 5.66% semi-major and 7.06% semi-minor errors. Otsu on 70 matches gave 8.55%, 6.90%, 5.59% and 3.63%. Different detected subsets prevent a direct accuracy ranking from these conditional errors. Across all scenes, mean absolute count/density errors were 35.56% versus 23.70% and total-area/occupancy errors were 13.97% versus 4.28%. A count can look correct when FP cancel FN. [Matched distances and angle deviations](matched_geometry.csv)

[Noise curves](accuracy.png) · [Measurement curves](measurement.png) · [Visual examples](noise_examples.jpg) · [Critical levels](critical.csv)

Seeded salt and pepper replace the specified fraction of pixel locations with zero or the channel peak, 4095 or 65535. Median uses 3 × 3 independently in each plane. PSNR compares central input or processed intensities to clean native or simulated intensity using 20 log10(peak/RMSE). The independent L2 check passed within 1e-7 dB. The measurement chart averages input dB by rate and displays scene-mean absolute relative errors. Missing geometry is excluded. Read the underlying counts when detections vanish.

|Added noise %|Watershed raw F1|Median F1|Raw IoU|Median IoU|
|---|---:|---:|---:|---:|
|0|.730|.699|.764|.757|
|1|.373|.697|.756|.757|
|5|.184|.669|.761|.756|
|10|.146|.677|.689|.756|
|20|.206|.575|.410|.759|
|30|.213|.352|.294|.749|
|50|.028|.196|.121|.409|

The 5% result shows why region agreement alone is unsafe for counting. Extra fragments preserve area but raise FP. Median filtering helps impulse-contaminated cases and has a measurable clean cost.

critical.csv records all 13 ratio metrics per method, branch, case and reference. First observed absolute error strictly over 10% follows increasing noise rate. If the clean error already exceeds 10%, infinite input PSNR means baseline bias, not a noise threshold. Undefined, incomplete and uncrossed series remain distinct. Prior good levels and recoveries document nonmonotone cases. For example, on C1_Bright_sim1 unfiltered Watershed, both mean axes first exceeded 10% at 5% (18.84 dB), mean perimeter at 10% (15.81 dB), while count and total area failed even clean. Matched center and orientation changes use µm and axial degrees, since percentages of arbitrary coordinates are inappropriate.

## Native evidence

[Eleven-field stability](native.csv) · [By acquisition](stability.csv) · [Sparse agreement](sparse.csv) · [Review sheet](review.jpg) · [Blind native crops](blind_native/)

The eleven central 512 × 512 CZI fields cover both C1 channels and AF Z52/112/163, Z26/82/119 and Z140/217/299 respectively. Context is smaller than the original 725-plane analysis, so field truncation affects eligibility. Physical02 and 03 full-plane results remain in their original folders. At 5% median, native clean-reference IoU was .985 for Physical02 on six defined fields and .983 for Physical03 on five. Otsu gave .794 on eight, Watershed .686 on nine. Different valid denominators prevent treating this as a leaderboard.

The two original reviewed C1 1024² fields are reused only for sparse development agreement. Physical02 covered 84.35% of reviewed Brightfield interior and 39.53% of reviewed wall pixels. DsRed coverage was 56.44% and 12.87%. Physical03 gave 84.35% and 39.51% on Brightfield and 76.29% and 16.86% on DsRed. Unreviewed and uncertain pixels contribute nothing. Higher interior coverage can include more walls.

The smallest useful diagnostic set is one paired C1 field and three AF centers with adjacent context. The blind folder contains native-count PNGs with signed Z offsets. Review visible enclosure versus open channels, competing splits and truncation without overlays first. Orange in review.jpg means at least two classical predictions outside both physical masks. This flags possible misses only. Violet shows frame-connected low signal. These images can adjudicate disagreements but cannot supply independent generalization evidence because these acquisitions have already informed development. Independent biological precision and recall require exhaustive blinded references on untouched specimens. No real TP, FP or FN were inferred.

## Reproduction

From the project root use the existing virtual environment, native data and frozen models. Run src/eval_cases.py, eval_metrics.py, eval_report.py, eval_views.py, eval_examples.py, eval_check.py and eval_book.py in that order with the project interpreter. Use a separate project copy with empty audit destinations for fresh execution. Case checkpoints allow resuming a consistent run. The notebook independently recomputes all nine predictions for one native and one simulated input. All 26 case archives were checked, including original CZI pixel correspondence, 5,166 score rows, matching identities and relative-error arithmetic.
