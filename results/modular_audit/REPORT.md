# Bounded instance correction | STOP for production

The clustered-impulse correction removed the extreme 5% fragmentation. Keep it and the separate region layer for research. Do not release automatic counts or substitute these measurements for historical results. Seven fields met the inherited checks, five met those checks plus 5% and 10% noise. No bulk inference or new training.

[All comparison panels](index.html) · [Gate checks](gates.csv) · [Scores by field](scores.csv) · [Freeze](freeze.json)

## Failure mechanism

The previous saturation safeguard retained neighboring high-rail impulses. At 5% the remaining bright clusters punctured dark interiors, introducing distance maxima inside otherwise stable parents. At 10% the earlier dense-noise fallback removed many such clusters. This explains the nonmonotone response in these tests. Parent numbers refer to the old noisy mask. Each linked crop has its own bounds.json with XY coordinates.

|Field and crop|Old holes clean → 5%|Old local peaks|Old markers|Old measured|5% guard with old separation|5% persistent seeds without merging, measured|Final clean → 5% → 10%|5% final object F1|
|---|---|---|---|---|---:|---:|---|---:|
|[C2 112](C2_AF555_112/failure.jpg)|23 → 576|159 → 1204|8 → 131|8 → 100|8|29|8 → 8 → 8|1.000|
|[C2 163](C2_AF555_163/failure.jpg)|26 → 609|228 → 1325|14 → 143|13 → 115|14|47|10 → 10 → 12|0.900|
|[C3 217](C3_AF555_217/failure.jpg)|26 → 907|192 → 1811|7 → 199|7 → 149|8|42|3 → 4 → 4|0.857|
|[C3 299](C3_AF555_299/failure.jpg)|96 → 949|445 → 2171|10 → 225|6 → 159|8|40|8 → 5 → 10|0.462|

C3 217 noisy parent 4 contained 153 seeds. The final output has fewer clean sections too. A stable union cannot establish the true number. At C2 163 a split remains despite equal counts. C3 299 shows a merge and loses 37.5% of its measured count. In ablation.csv filter and peaks use the final clean measurement as reference. Compare their raw count columns for effects of removing steps. See trace.csv for the old failure and qc.csv for corrected holes and pixel fractions.

## Locked procedure

1. Preserve supported saturation, revisiting residual high rails only when the blind filter already changed at least 0.1% of all pixels from peak. Replace residual peaks only with available nonrail neighbors and local nonrail maximum below half range. A genuinely clipped isolated structure can still resemble contamination. No reference or injected rate enters inference.
2. On AF555, combine nearby planes with physical Z weights. Prefer the native robust threshold when below global Otsu, otherwise use relative contrast and frozen Otsu scaling. C1 uses the relative route with reversed Brightfield polarity. All nine clean native AF fields took the native route. The central-plane diagnostic in profiles.csv gave mean resolved-core fractions of 21.77% robust, 6.46% global Otsu and 6.95% relative. This measures support, not accuracy. Threshold ordering reversed on the nine AF regression cases. Route choice may depend on the simulation domain.
3. Preserve enclosed regions separately from frame-connected paths. Use calibrated clearance maxima persisting at one and two smoothing scales for watershed. Consider merging where saddle drop is below the calibrated radius or saddle height reaches 65% of the smaller peak. Require weak gradient support on more than half the contact. Deep necks or supported interfaces can survive. These are frozen engineering choices, not biological constants.
4. Only measurement requires physical clearance, multiple pixels, a closed contour and valid ellipse. For each field labels{0,1,5,10}.npz contains region, markers before merging, instances, measured, state, points and lengths. State 0 is residual material hypothesis, 1 measurable, 2 unresolved, 3 frame-connected including possible exterior and partial networks. No automatic exterior truth. objects*.csv holds measurements. All 44 archives passed support equality, contour closure, area, ID and geometry checks. These are 2D sections with AF neighboring-plane context, not independent 3D bodies.

## Synthetic regression

15 reused scenes, 165 complete targets. These cases informed diagnostics and are not fresh validation. loss.csv gives sequential old matched counts of 39 after enclosure, 51 after separation, 45 after clearance and 44 after persistence. Rim, contrast and fitting removed no further matches. Thus the main deficit was already present before eligibility. These are conditional changes, not independent causal estimates.

|Output|Precision|Recall|Object F1|Mask IoU|Splits|Merges|Count & density error|Occupancy error|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|Frozen|88.89%|87.27%|88.07%|85.79%|1|7|9.09%|10.86%|
|Otsu|74.82%|63.03%|68.42%|85.73%|1|28|18.18%|10.81%|
|Physical02|71.70%|23.03%|34.86%|30.96%|0|10|67.88%|64.79%|
|Repair|88.00%|26.67%|40.93%|29.92%|0|4|69.70%|65.60%|
|Watershed|74.51%|92.12%|82.38%|77.13%|1|0|34.55%|20.20%|
|instances|85.16%|93.94%|89.34%|85.38%|2|1|12.73%|10.90%|
|measured|94.27%|89.70%|91.93%|84.43%|1|1|10.91%|11.63%|
|region|68.18%|63.64%|65.83%|85.38%|1|28|15.15%|10.90%|

Region rows score connected parents as objects. Instances include unresolved candidates. Measured excludes them. Separation reduced parent merges from 28 to one without changing the region union. Eligibility reduced hits from 155 to 148 and false positives from 27 to nine. All 30 linked lobes but only 24 of 30 touching targets matched at instance level. Elongated matches fell from 15 to ten at measurement. Frozen still has slightly better union IoU and count error. See shapes.csv and synthetic_trials.csv. Three shared seeds per scene at each noisy level. Both dB fields describe input, not post-filter PSNR.

## Native stability at 5%

Each primary output is compared with its own clean output. Precision and recall here refer to retaining those clean objects. No exhaustive independent native labels exist. One shared realization per field and level. Means across fields, total split and merge events. Synthetic object scores above pool matches. Match one-to-one at IoU ≥ 0.5. A split or merge requires at least two overlaps each covering ≥10% of the smaller object. IoU is binary union-mask overlap for the named layer. Absolute relative count and density errors coincide on fixed fields, as do area and occupancy errors. Undefined denominators are excluded.

|Output|Precision|Recall|Object F1|Mask IoU|Splits|Merges|Count & density error|Occupancy error|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|Frozen|85.47%|83.28%|84.33%|87.58%|73|48|3.54%|5.37%|
|Otsu|31.39%|37.18%|28.85%|41.65%|26|16|317.48%|6553.80%|
|Physical02|30.15%|19.31%|15.42%|22.86%|52|20|95.96%|73.60%|
|Repair|35.26%|48.13%|37.54%|94.54%|72|75|674.47%|2.75%|
|Watershed|15.38%|15.28%|13.02%|30.67%|1170|1617|90.47%|65.54%|
|instances|71.31%|73.06%|71.93%|99.51%|34|35|8.91%|0.28%|
|measured|89.63%|89.04%|88.91%|99.52%|12|9|7.71%|0.29%|
|region|71.37%|72.85%|71.88%|99.51%|24|30|8.44%|0.28%|

At 1%, measured F1 rose from 0.856 to 0.965. At 10% it slipped from 0.879 to 0.872 and count error rose from 6.44% to 11.80%. Frozen has lower 5% count error, despite worse matched stability. No universal winner. See native.csv and synthetic.csv.

## Acceptance and reproducibility

C2 52 (68 vs 52 resolved parents) and C3 140 (46 vs 35) exceed the 30% fragmentation allowance. C2 163 and C2bis 26 fail crop translation. C3 217 exceeds count tolerance at 5 and 10%, C3 299 at 5%. Passes are C1 Brightfield and DsRed, C2 112 and C2bis 82 and 119. Six fields had no positive clean crop for transform scoring, including C2bis 82 and 119. Those tests remain unassessable. The prior supported area retained was 95.83% for Brightfield and 100% elsewhere. This is pixel retention, not proof of correct separation.

From project root use .venv/Scripts/python.exe on src/mod_trace.py, mod_profiles.py, mod_model.py, mod_benchmark.py, mod_native.py, mod_visual.py and mod_gate.py in order (all in src). Existing project inputs and baseline caches required. Use a project copy for replay to preserve audit files. The model hash is checked against freeze.json. No fresh holdout was consumed. No additional tuning was performed after scoring.
