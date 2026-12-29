# Targeted stabilization decision

Retain Modular. No production changes or 725-plane rerun. All proposed additions remain unconfirmed. The checkpoint captures the existing release and early trial work before the later checks. It is a source and metadata archive, not a backup of the CZI files or result trees. Extract checkpoint.zip to a separate directory for recovery. FILES.txt lists this trial's files relative to the project root.

## Design

Five full development fields informed an outward gradient refinement and an additional enclosed-basin test. The first restricts movement to the physical smoothing scale and checks topology. The second requires clearance, rim contrast, gradient support and separation from measured masks. Gradient evidence was sampled across the wall radius after the initial one-pixel support test. See initial.py and frozen.json. Neither method receives the clean reference during inference.

After freezing, five new simulated fields (seed 541490, 55 targets) and five native development crops were run with paired perturbations at 0, 1, 5, 10, 20, 30 and 50 percent, raw and auto, two repeats per nonzero rate. Native stability uses method-specific clean masks. It cannot establish accuracy. The original frozen benchmark remains separate.

## Clean synthetic results in percent

|Method|TP/FP/FN|Precision|Recall|F1|IoU|Dice|Boundary F1|Count and density error|Area and occupancy error|Mean perimeter error|Major/minor errors|
|---|---|---|---|---|---|---|---|---|---|---|---|
|Modular|43/7/12|86.00|78.18|81.90|78.27|87.63|51.47|23.64|17.74|8.78|12.88/13.68|
|Refined|43/7/12|86.00|78.18|81.90|81.56|89.72|66.08|23.64|14.60|10.75|13.31/14.74|
|Combined|46/8/9|85.19|83.64|84.40|86.06|92.39|64.70|20.00|10.01|6.74|9.64/10.79|

Object counts pooled at IoU 0.5. Other columns average defined field values. One split and two merges in every arm. See matches.csv for matched objects and metrics.csv for matching sensitivity. Union boundary scores include holes and omit instance seams. Physical tolerance falls below a pixel for C2 and C3. Modular scores 62.43, 81.27 and 84.97 percent at 1, 2 and 3 pixels. This sensitivity explains part of the gap between object and edge scores. The ellipse control recovered axes 59.892 and 31.928 for 60 and 32. A hole reduced area by 81 pixels and increased perimeter from 312.25 to 348.05 with the same outer ellipse. Ellipse area cannot replace mask area.

## Native results

Full development Brightfield 143 to 145, DsRed 51 to 60, C2 Z112 8 unchanged, C2bis Z82 9 unchanged and C3 Z217 3 unchanged. Six of nine DsRed additions predominantly intersect frame-connected regions, risking false closure. Compare final_* panels, geometry and proposals with dsred_additions.jpg. High watershed counts alone cannot resolve open structures.

Full-field 10 percent noise, seeds 202000 and 202001, five fields including Z124, Z104 and Z245. Mean percentages in Modular / Refined / Combined order are F1 91.55 / 91.55 / 90.96, IoU 96.86 / 96.72 / 96.40, count error 13.55 / 13.55 / 13.57 and occupancy error 3.097 / 3.088 / 3.374. C3 baseline 3 to 6 on the first seed came from three disjoint additions, not splits. On the second seed 3 to 3 hid a loss and an addition. C2bis gained one large region in both draws.

crossings.csv gives first sampled error above 10 percent per metric, repeat and condition. Baseline failures have no finite onset. Undefined denominators stay missing. A later recovery means the crossing is not monotone. Combined auto C3 crop count failed at 1 percent in both draws (22.98 and 23.09 dB input, 71.72 and 71.97 dB filtered). C2 crop count was undefined. High PSNR cannot certify topology. Archived 3D C2 and C3 clean ROI references were empty. C2bis lost both reference objects at 10 percent raw. Do not generalize this to whole volumes.

C3 Z358–360 occupancy was 32.03, 11.32 and 32.08 percent. The middle plane shifted roughly 20.6 points to open regions. A diagnostic 2 percent threshold reduction restored enclosed fraction from 11.36 to 31.96 percent. This implicates threshold sensitivity without establishing specimen loss.

## Axial association

Registered section labels generate overlap edges at 10 percent of the smaller area. ID continuation requires unique adjacency, at least half overlap, area and aspect similarity ratios at least 0.5 and displacement within the smaller equivalent radius plus axial spacing. No gap bridging. Split and merge events stop continuity. Existing volumetric IDs remain separate. The three linked.png panels share coordinates across orthogonal views and centroid paths. These are static hypotheses. Of 12,124 section detections, tracks.csv reports 335, 46 and 975 multi-section tracks for C2, C2bis and C3. Branches, truncation and coarse Z sampling prevent an independent channel count.

## Reproduction

From the project root run .venv\Scripts\python.exe -m studio.submission_book to execute the evidence notebook from saved records. For recomputation use a separate project copy retaining original release data and frozen.json. Run the same command replacing submission_book successively with anomalies, associate, track_panels, final_panels, paired_refine, submission_check, submission_report and submission_book. The initial development trial used initial.py in place of studio/refinement.py with refine_dev before freezing. Do not substitute that snapshot into the working release. Only the analysis replay reads existing trials without repeating segmentation.
