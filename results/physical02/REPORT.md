# Native hydrogel analysis | physical02

[Browse all 725 planes](index.html) · [Coverage and warnings](coverage_flags.csv) · [Sections](morphometry.csv) · [Compliance](COMPLIANCE.md)

**Research use only.** All planes completed and passed computational readback. None passed into a scientifically accepted release. The prior auto01 gate remains unchanged. The new frozen checks failed 31 of 192 tests. No additional learning, reviewer labels or pseudo-label approvals were used.

## Full-image results

|Channel|Planes|Sections with fits|Zero planes|Unresolved enclosures|Mean sections/mm²|Mean occupancy %|Median radial RMS|
|---|---:|---:|---:|---:|---:|---:|---:|
|Brightfield|1|254|0|215|41.80|27.64|0.150|
|DsRed|1|61|0|60|10.04|16.37|0.106|
|C2|197|2151|0|16187|26.75|13.83|0.113|
|C2bis|144|1079|10|1231|18.36|15.53|0.083|
|C3|382|1023|119|149277|26.24|18.05|0.105|

Counts are cross sections. Adjacent Z images can intersect the same physical structure. Paired C1 modalities are dependent. Density divides by full field area, occupancy by full field pixels. Means include empty planes. Neither quantity corrects for exterior or estimates specimen porosity. See [depth trends](depth.png). The large discrepancy between paired modalities means visible structure and illumination still affect selection. Empty planes signify no qualifying enclosure and cannot establish absence.

## Bounded correction and evidence

Native CZI planes and calibration are recorded in planes.csv with hashes. Pixel pitch in µm is 1.09524 for C1, 0.311963 for C2 and C2bis, 0.155981 for C3. C1 uses local background compensation with opposite Brightfield and DsRed polarity followed by Otsu. AF555 uses physically weighted adjacent planes and an XY Gaussian. The central threshold uses the median plus three robust deviations (1.4826 MAD). The threshold varies by plane. See ../../configs/physical02.json and ../../src/phys_model.py for the scale choices. These are operational hypotheses.

The pilot tested raw adjacent rim evidence against boundaries estimated on smoothed data. That mismatch rejected all AF pilot candidates. Measuring rim support at the segmentation scale yielded 8, 9 and 4 persistent sections on C2 Z112, C2bis Z82 and C3 Z217. See *_pilot.csv and *_pilot2.csv. This demonstrates sensitivity to measurement scale. Shared signal makes rim evidence correlated with segmentation.

Four-connected enclosed regions must persist at finer and coarser scales with overlap exceeding half the larger component, majority rim support and, for AF, corresponding evidence on at least one adjacent plane. There is no minimum area filter or ellipse constraint. This favors stable sections and can miss fine or oblique pores, particularly at coarse axial pitch. [Config 3 examples](small.png) include ID 182 (54 pixels, weak wall evidence), 132 (70 pixels, near a bright wall) and unresolved 107 (68 pixels). Persistence alone cannot distinguish a real lumen from a wall defect. C3 accounts for 149,277 of the 166,970 unresolved enclosures.

## Reading the outputs

Use provisional725/{key}/zNNNN/ with zero-based Z. mask.png codes are 0 material hypothesis, 1 persistent enclosure, 2 other enclosure and 3 frame-connected low signal. The last category can include partial sections, exterior and open channels. No forced closure or biological exterior assignment. overlay.jpg is display-only, with cyan candidates, yellow outlines, red unresolved regions and purple frame-connected boundaries. objects.csv and evidence.csv separate geometry from support. geometry.npz holds labels and concatenated closed loops in points (ID,x,y), split by lengths, including holes. done.json records completion. The execution log includes a recovered missing-import failure. Use verified.csv in each channel directory and release.json for final status.

morphometry.csv stores unique section uid, local id, calibrated ellipse center x_um,y_um and pixel coordinates relative to the upper left pixel center. The longest-area outer contour supplies the constrained ellipse fit. a and b are semi-axes in µm. angle_deg is clockwise from image X modulo 180° and unreliable near circularity. Empirical area counts pixels times calibrated pixel area. Perimeter sums all contour loops in µm. ellipse is πab in µm². Circularity is 4πA/P², aspect a/b and eccentricity sqrt(1−(b/a)²). radial_rms is dimensionless deviation from unit radius in fitted ellipse coordinates. High residuals warn against replacing contours with ellipses. All 4,568 IDs are unique and have finite geometry.

## Stability and failures

[Methods](methods.png) · [Stress](stress.png) · [Full checks](invariance.csv) · [Classical comparisons](classical_stability.csv)

Sobel nonmaximum suppression and Canny hysteresis produce barriers. Four-connected complement reconstruction excludes frame-connected regions. Otsu supplies an intensity partition and Watershed uses distance and neck evidence for splitting. Compare detector boundary F1 separately from reconstructed region IoU, Dice and instance F1 (one-to-one IoU above 0.5). Boundary tolerance uses the physical scale. The independent methods ran on five development images with matched crop stress tests. Only the persistent method ran across 725 planes. Different fields of view preclude ranking full-plane and crop scores together.

[Bright matrix](synthetic.png) defeated persistence on all six controls. [Bright rim](synthetic_rim.png) region IoU was 0.820 circular, 0.804 elliptical, 0.652 elongated, 0.791 irregular, 0.796 touching and 0.771 connected. The connected case merged instances with zero instance F1. Shape flexibility does not guarantee separation.

Frozen parameters and exposure history are in frozen.json and exposure.csv. Reserved planes C2 52/151, C2bis 53/26 and C3 247/293 were separated from prior sparse experiments, but historical dense processing touched these stacks. These are same-acquisition stress checks. No independent specimen or exhaustive biological truth was available. Aligned comparisons use common valid support under quarter turn, translation, scale 0.8, contrast 0.8, illumination ramp, threshold perturbations and filtered impulse noise. Empty pairs do not pass. Brightfield failed eight checks in one sparse-label crop, C2 failed one translation check and C3 failed 22 including 16 empty crop checks. Reserved tests passed 45/48. C3 Z293 failed scale, ramp and filtered 1% noise. No post-assessment tuning.

## Impulse noise

[PSNR](noise.png) · [Errors](errors.png) · [300 trials](impulses.csv) · [Crossings](critical.csv)

Six seeded salt-and-pepper rates (1, 5, 10, 20, 30 and 50%) with no additional filter or 3×3 median. Detector smoothing remains active. Five full images and four classical detectors on five corresponding crops. PSNR = 10 log10(peak²/MSE) against native center intensity, peak 4095 for C1 and 65535 for AF. Absolute relative changes compare to clean detections. Undefined baselines cannot establish a crossing. *_pairs.csv describes matched objects only, so consult count and total area for disappearances.

|First input PSNR in dB above 10% error|Count raw|Count median|Total area raw|Total area median|
|---|---:|---:|---:|---:|
|Brightfield|25.05|12.04|10.28|none observed|
|DsRed|18.91|11.12|18.91|8.90|
|C2|23.13|23.13|16.17|6.16|
|C2bis|23.08|16.13|23.08|8.34|
|C3|23.05|23.05|23.05|10.05|

These are the first failing sampled input levels in increasing noise order for the persistent method. critical.csv also provides processed PSNR, previous passing levels and recoveries. One realization per rate, nonmonotone recoveries and failures at the first rate prevent an exact universal threshold. Median filtering often protects area while counts remain unstable. This measures clean-reference stability only.

## Volumetric extension

[Views](volumes.png) · [Table](volumes.csv)

C1 is 2D. AF section measurements use 2.5D support. The separate 3D analysis uses calibrated Gaussian smoothing in XYZ, per-plane robust thresholds on the volumetric signal and six-face connectivity across all 723 slices. All component voxel totals were read back. In provisional3D/{key}, slices.csv and global_ids.npy map compressed local labels to global components via phys_volume.volume_slice. components.csv.gz stores voxel counts, physical volumes and boundary contact.

|Stack|Z µm|Low signal %|Components|Closed|Closed spanning multiple planes|
|---|---:|---:|---:|---:|---:|
|C2|0.62|77.67|2019|1469|454|
|C2bis|2.95|79.92|112|82|3|
|C3|0.34|82.01|35542|34504|7444|

A dominant connected component includes possible exterior. Closed means disconnected from the volume faces. Many single-plane components and just three multi-plane enclosed C2bis candidates limit physical interpretation. No interpolation recovers missing Z evidence.

## Reproduction

Run from the project root in PowerShell with the existing .venv, data, previous calibration assets and configuration. Use a separate project copy with fresh physical02 output and notebook destinations for a clean rebuild. Keep the existing run intact. For recovery the full worker reuses completed checkpoints. The two executed notebooks recompute selected examples and summarize saved products.

~~~powershell
$python = ".\.venv\Scripts\python.exe"
foreach ($step in "history","model","protocol","full","verify","noise","compare","shape_control","figures","volume","render","index","books","receipt") {
    & $python -B "src\phys_$step.py"
    if ($LASTEXITCODE -ne 0) { throw "Failed at $step" }
}
~~~

The historical first pilot is retained as evidence. The corrected model regenerates the second pilot. Original full run used five workers via phys_full.py 5. Default is four. checksums.sha256 covers shared physical02 scripts and top-level numeric and visual outputs. See notebooks 13 and 14 for executed analyses.
