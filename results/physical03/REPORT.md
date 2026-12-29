# Physical03 | Native correction audit

[Atlas](index.html) · [Methods and rerun instructions](METHODS.md) · [Summary](summary.csv) · [Every plane](comparison.csv) · [ID decisions](changes.csv) · [Measurements](morphometry.csv)

**Recommendation. Keep physical02 as the reference and use 03 for disagreement analysis.** Neither version supports a validated biological pore census. This bounded correction improves access to missed hypotheses, particularly DsRed, and flags questionable small components. It generalizes poorly as a universal exclusion rule. No historical masks were replaced.

## Delivery and paired results

725/725 native planes read, processed and verified. Source hashes matched. Zero remaining I/O failures. A schedule tuple/dictionary mismatch in final aggregation was fixed after per-channel readback. The saved verification tables were reused. All 2,985 supported sections have ellipse fits. 2,702 retained, 283 new and 1,866 downgraded. The new and retained sets are provisional. Individual UIDs refer to channel, Z and local component, not distinct physical bodies. Baseline enclosures and alternate hypotheses should not be added together as an independent count.

|Field|Count 02 → 03|New / downgraded|Section area sum mm² 02 → 03|Mean density/mm² 02 → 03|Occupancy % 02 → 03|Empty 02 → 03|
|---|---:|---:|---:|---:|---:|---:|
|Brightfield|254 → 107|5 / 152|1.679 → 1.429|41.80 → 17.61|27.64 → 23.52|0 → 0|
|DsRed|61 → 51|8 / 18|0.995 → 1.139|10.04 → 8.39|16.37 → 18.75|0 → 0|
|C2|2151 → 1344|219 / 1026|11.122 → 7.398|26.75 → 16.71|13.83 → 9.20|0 → 40|
|C2bis|1079 → 826|40 / 293|9.131 → 7.396|18.36 → 14.05|15.53 → 12.58|10 → 35|
|C3|1023 → 657|11 / 377|7.038 → 6.991|26.24 → 16.85|18.05 → 17.93|119 → 138|

The upper quartile of prior areas was retained in 84.0%, 68.9% and 100% of cases for C2, C2bis and C3 respectively. This diagnostic stratification was never an eligibility cutoff. C2 and C2bis lost substantial large-section evidence outside their reference planes. The new native contrast test penalizes dim walls and the distinct-core test penalizes narrow structures. Use their 02 contours for sensitivity comparisons. The 03 measurement table cannot be interpreted as a corrected lower bound because false positives remain possible.

## Native visual evidence

[Overview](methods.png) · [Brightfield](C1_Bright_panel.jpg) · [DsRed](C1_DsRed_panel.jpg) · [C2](C2_AF555_panel.jpg) · [C2bis](C2bis_AF555_panel.jpg) · [C3](C3_AF555_panel.jpg)

Each sheet includes the raw display, alternate preprocessing, four unchanged independent detector outputs, both segmentation versions, ID colors, contours, ellipses and unresolved/frame hypotheses. Display stretches differ. Use native counts for quantitative comparison.

[Paired fields](pair.png) · [Registration](registration.csv) · [Edge support](edge_summary.csv)

Phase correlation of local contrast gradient magnitudes estimated a global displacement of (−0.10,+0.25) pixels. Quadrant X estimates ranged from −2.40 to +0.62 pixels. Rounded local shifts changed IoU by under 0.004. Same-grid 03 IoU was 0.395. Registration is imperfect but fails to explain most disagreement. The Brightfield field reaches 4095 at the sampled 99th percentile. Global saturation and signed local contrast make intensity polarity unreliable across the image. No transfer of masks between channels was enforced.

The eight new DsRed sections retained mean boundary proximity to Canny of 60.8% and Sobel of 51.0%, within one calibrated sigma. The corresponding retained-section means were 43.3% and 38.4%. This supports inspecting these added contours. The five Brightfield additions had only 18.1% and 10.3% support. Treat these especially cautiously. The recovered contours are existing enclosures in alternate regional partitions, without edge gap bridging.

[Small components](small.png) · [Depth diagnostic](diagnostic.png) · [Adjacent-slice examples](transitions.jpg) · [Direct overlap](transitions.csv)

C3 Z217 IDs 107, 132 and 182 had edge fractions of 75.0%, 69.2% and 69.7% yet all failed the separate-core test. IDs 132 and 182 were downgraded, 107 remained unresolved. IDs 8 and 92 remained. C3 retained 99.3% of prior candidate area. These results do not prove that the small regions were artifacts.

## Empty planes and abrupt transitions

[All original empty planes](empty129.csv) · [Largest enclosure evidence](empty_evidence.csv) · [Depth bands](depth_summary.csv)

Of 129 earlier empty planes, four C2bis planes gained seven candidates. 125 remained empty and 88 previously positive planes became empty. Below 100 µm the 106 earlier empty C3 planes had median 88.9% frame connection and median sampled P99 minus median of 1,181 counts compared with 49.8% and 8,075 in positive planes. The ten early empty C2bis planes had 96.4% frame connection. Weak or sparse fluorescence and open pathways are plausible. The evidence cannot distinguish specimen absence from dim material.

At and beyond 100 µm, the 13 empty C3 planes had median 50.9% open signal against 51.0% for the other 74. At Z299 an 821,829-pixel enclosure has adjacent IoUs 0.990 and 0.989. Its rim fraction of 0.489 narrowly misses the 0.5 gate. At Z340 ID 238 has adjacent IoUs near 0.985 and rim 0.487. These are clear computational dropouts of spatially continuous hypotheses. Both remain unresolved in 03 because the rim rule was preserved. A zero value here cannot establish disappearance of a physical pore.

## Robustness

[Paired noise curves](errors.png) · [All trials](noise_comparison.csv) · [PSNR check](psnr_verification.csv) · [First severe collapses](collapse.csv) · [13 metric crossings](crossing_db.csv) · [Crossing details](critical.csv) · [Matched changes](matched.csv)

All 60 full-field trials used identical corruption to 02. Recalculation with L2 norm agreed within 0.0000001 dB. The native peaks are 4095 and 65535, independent of observed maxima. Input PSNR at the first count change over 10%, raw / median, was Brightfield 25.05 / 8.06, DsRed 18.91 / 11.12, C2 23.13 / 23.13, C2bis 23.08 / 8.34 and C3 16.10 / 23.05 dB. Use critical.csv for missing measurements, processed PSNR and nonmonotone recoveries.

C2 at 5% raw jumped from threshold 688 to 5,651 counts and C2bis at 1% from 669 to 1,732. Both lost all primary persistent components. C3 at 1% after median retained six primary persistent hypotheses but zero qualified under the additional support test. This is a new instability. At 1% raw C3 retained IoU 0.869 but internal islands increased total contour loops from 79 to 13,654. Mean perimeter rose by approximately 1,453%. The perimeter includes hole boundaries. See c3_perimeter.csv. Undefined shape measurements were excluded, never scored as zero error.

|Field|Mean impulse IoU 02 → 03|Stress passed 02 → 03|
|---|---:|---:|
|Brightfield|0.753 → 0.773|16 → 16 of 24|
|DsRed|0.710 → 0.679|24 → 24 of 24|
|C2|0.454 → 0.412|47 → 22 of 48|
|C2bis|0.327 → 0.327|48 → 32 of 48|
|C3|0.277 → 0.072|26 → 23 of 48|

[Stress tests](stress_comparison.csv) · [Summary](stability.csv) · [Gate](release.json)

117/192 passed against 161/192 before. Rotation and translation inverse alignment were verified by exact pixel equality on common native support. Scaling is lossy. All metrics are clean-reference stability on known acquisitions. The decline rules out recommending 03 as the new default.

## Spatial extension

[3D views](volumes.png) · [Existing 3D components](../physical02/volumes.csv)

The new display separates corrected 2.5D interiors, enclosed 3D IDs, dominant connected channels intersecting XY enclosure hypotheses and unresolved/open evidence. The graph and material reconstruction are unchanged. The largest connected low-signal component can include exterior. No independent volumetric pore identity has been asserted.
