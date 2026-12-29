# Native recovery and volumetric audit

**Decision — retain Modular and the existing blind 3D reference. Keep additions experimental.** No release or bulk inference. All earlier results remain in place. The earlier professor PDF was not found in the accessible project inventory, so the matrix follows the supplied specification.

## Evidence and comparisons

[Paired clean/noisy scores](planar.csv) · [Full-field means](field_summary.csv) · [Per-target analysis](targets.csv) · [Noise plots](comparison.png) · [Crossings](critical.csv)

320 planar rows include five generated scenes and five 512 px native crops across seven contamination levels plus five full native fields at clean and 10%. Four detectors share each corruption. One deterministic realization per case/rate. New simulator seed 1065928, shared underlying texture sources. The previously examined C1 fields cannot be independent specimens. New AF centers Z89, Z61 and Z181 are selected probes from previously seen stacks. No assertion of untouched specimen-level holdout. The five-field result cannot replace the earlier eleven-field gate.

|Full plane|Modular clean → 10%|Classical recovery|ML recovery|
|---|---|---|---|
|[Bright](fieldC1_Bright.jpg)|143 → 143|143 → 143|143 → 143|
|[DsRed](fieldC1_DsRed.jpg)|51 → 50|51 → 50|52 → 51|
|[C2](fieldC2_AF555.jpg)|9 → 9|9 → 9|12 → 13|
|[C2bis](fieldC2bis_AF555.jpg)|9 → 9|9 → 9|9 → 9|
|[C3](fieldC3_AF555.jpg)|9 → 15|11 → 16|21 → 26|

Compared with Modular, recovery with ML changes macro 10% native F1 from 89.11% to 91.73%, mean absolute relative count error from 13.73% to 6.81% and total area error from 0.487% to 0.489%. In C3 an increase of five on 21 produces a smaller relative change than six on nine. This denominator effect and possible wall defects preclude promotion. Watershed produced 11,309 clean candidates on C3 alone. Apparently low count variation cannot validate severe fragmentation.

[Details](details.png) · [C3 gallery](C3_additions.png) · [Addition table](additions.csv)

The new DsRed contour surrounds a visually plausible elongated dark region with a weaker lower-right rim. The C2 example lies at a textured wall junction. All twelve C3 additions are small features near bright material (0.90–8.66 µm²). Their identity is unresolved. The addition check verified every prior measured ID and pixel on all ten full-plane runs.

[Generated accuracy](synthetic.csv) · [Matched and missed](misses.png)

On 55 generated clean objects, Modular and both additions obtained 50 TP, 8 FP, 5 FN, two splits and one merge. No extra TP or FP at any rate. Watershed found two targets missed by Modular but lost three other matches and produced 17 more false positives at baseline. The conservative proposal rule cannot replace overlapping parents. Misses include three uncovered objects, a partially covered DsRed target and a C3 target intersecting four fragments. No improvement in separation is demonstrated.

## Method and reference audit

[Annotation audit](audit.csv) · [Blind packet](blinded/README.md) · [Frozen 2D](freeze2.json)

Two reviewed exports have 235455 and 224263 semantic interior pixels respectively, including 85675 and 39101 without instance IDs. Neither contains exterior labels. The earlier draft was excluded to avoid duplication. Unknown pixels were not used. Reviewed paired C1 fields remain development evidence only. No new pseudo-labels entered training.

Hardware check found 16.86 GB RAM, 20 logical CPUs and an RTX 3070 Ti Laptop GPU. PyTorch was absent. One paired sparse field, no vetted AF555 masks and no independent specimens do not justify adding a U-Net runtime here. Two regularized class-balanced logistic models used 72000 sampled pixels across 15 retired generated scenes at clean and 10%. Covariates include polarity-corrected local signal, contrast, Sobel magnitude, scale difference and adjacent-plane variation. Scores indicate synthetic interior and rim support. No probability calibration for native microscopy is implied.

Modular supplies existing parent reconstruction and saddle-based merging. Complete Watershed proposals disjoint from Modular instances receive at most a one-pixel Otsu-supported extension away from strong edges. The classical route requires positive local contrast, majority Otsu overlap and majority rim evidence. ML can admit additional proposals with quarter rim support and mean interior and boundary scores at least 0.5. These provisional cutoffs were fixed before testing. Scores cannot reject existing instances. Retain the prior ML candidate classifier as a separate comparator. Blind packet B1–B6 is location-selected. B7–B11 are prediction-disagreement samples and must never serve as independent accuracy evidence.

## Volumetric findings

[288 runs](spatial.csv) · [Fixed-context test](context.csv) · [C3 sections](trace.png) · [C3 components](c3_trace.csv) · [Frozen 3D](freeze3.json)

The study includes 17 × 96 × 96 trace crops, 33 × 192 × 192 wider windows at the same centers, 23 × 128 × 128 additional native windows and related phantoms with changed sampling extent and texture seeds. Wide windows use 0/5/10%. Other windows use all seven rates. Blind reuses Studio. Shield replaces discordant rails from physically sampled median neighbors. Median and none use the slab reconstruction. A lateral-diagonal footprint is planar at these Z spacings. True XYZ context enters Gaussian filtering, gradient, sampled EDT, face connectivity and volumetric watershed. No axial detail is invented.

|Native window|Blind clean eligible small → wide|Wide 5% Dice blind → shield|
|---|---|---|
|[C2](wide_C2_AF555.png)|0 → 3|57.78% → 84.62%|
|[C2bis](wide_C2bis_AF555.png)|0 → 4|69.39% → 59.38%|
|[C3](wide_C3_AF555.png)|1 → 0|undefined → undefined|

Changes reflect both context and signal estimation. With the larger shield reconstruction held fixed, clipping alone made seven additional clean C2 voxels face-connected, none in C2bis or C3. C2bis classified 156439 central voxels as void in wide context versus 96526 in small context. Window-dependent normalization and thresholding remain a major failure.

C3 Z217 clean blind had one eight-voxel candidate spanning two sections. At 5%, all eight remained inside a 13-voxel candidate and another five-voxel object appeared. Dice was 16/26. The global void changed by just five voxels. Surface grew from 1.198 to 2.648 µm², holes 71 → 67 and markers 28 → 20. This failure is not a marker explosion. At 10% no original voxel remained eligible. Shield had zero Dice at 5% and 52.17% at 10%. No promotion.

Seam labels initially failed exact equality. The original freeze is archived. Canonical union by earliest label fixed ordering without changing thresholds. All 36 shield runs at 0/5/10% matched single-block arrays exactly, including labels, network IDs and markers. Forty additional randomized connectivity checks passed. Overlapping Z processing bounds filter memory. Global connectivity arrays and component bounding boxes are still resident. A 16 Mvox guard remains. Face codes in benchmark archives mark crop contact (1), known acquisition boundary (2) or both (3). No face contact proves biological exterior. Network IDs preserve open paths without forcing splits. The GUI marks face contact generically. Prior axial correspondence remains available in [edges](../volume/edges.csv).

## Measurement definitions and release matrix

Native references are each method's clean output. Synthetic targets are exact generated identities. Object matching is one-to-one at IoU ≥ 0.5. Multiple overlaps each covering ≥10% of the smaller object flag splits or merges. Error is absolute change divided by absolute reference. Density errors equal count errors at fixed support. Area and volume errors concern eligible objects. Porosity includes all candidate void. Surface distance is in µm. PSNR uses the metadata peak against original samples. Critical rows identify the earliest observed >10% error by increasing contamination, including baseline failures and later recoveries. Undefined references stay missing. Field and wide series are sparse. Do not infer continuous thresholds.

|Requirement|Status|
|---|---|
|1 Audit and preserve|Completed. Prior application files in original/|
|2 Native evidence|Packet prepared. Independent accuracy unavailable|
|3 Learned recovery|Implemented and evaluated. U-Net deferred|
|4 Hybrid recovery|Experimental. Existing false splits unresolved|
|5 Volumetric context|Verified within ROI limit. No whole-stack acceptance|
|6 3D robustness|Executed. C3 and C2bis fail reliability|
|7 Four conditions|Executed on bounded paired cases. No independent biological test|
|8 Engineering targets|Partial. Existing gates unchanged|
|9 Application|Integrated. Live screenshots and exports in this directory|
|10 Production|Blocked. Existing provisional outputs retained|

### Operation

Launch HydrogelStudio.cmd. Advanced research → Recovery or ML recovery → Run. Added and Declined show proposal pixels before eligibility, while Measured shows eligible sections. Rim score and Probability show learned support. Declined proposals are not confirmed negatives. For AF555 use 3D ROI and shield, then Networks or Volume → Frame connected. All optional routes remain experimental. [Live test](ui.log) · [Added](Added.png) · [Rim score](Rim_score.png) · [Networks](networks.png) · [3D](volume.png)

Replay from project root using .venv/Scripts/python.exe -m studio.NAME in this order on a separate project copy with empty results/studio/recovery. Run recovery, recovery_eval, slab_eval, context_check, recovery_report, misses, diagnostic, additions and recovery_test. Preserve historical dependencies including the retired synthetic scenes. Only the measurement scripts receive references and injected rates.
