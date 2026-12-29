# Physical03 execution notes

All sections are research hypotheses. Use the paired ledger changes.csv to locate retained, newly supported and downgraded IDs. The 02 masks and measurements remain in ../physical02. IDs are local to a channel and plane. A recovered ID indicates a new candidate under the rules, never a proven missed pore.

## Bounded correction

The 02 signal and multiscale partition run first on every native CZI plane. The original component IDs and eligible shapes are preserved for direct comparison. Additional enclosures use new IDs above the primary label range. Thresholds were fixed after one pilot identified a mismatch between the edge scale and the wall scale. No model training or annotations were added. All images were previously exposed to the project. This is a paired computational comparison.

For C1, retain the signed background-compensated primary path. The alternate path smooths at the channel scale and uses the signed deviation from a box mean divided by local RMS deviation stabilized with the measured noise estimate. The window spans four estimated wall widths. Use the larger of zero and the local-normalized field Otsu threshold. Recover only closed low-signal components without overlap with primary enclosures. There is no forced gap filling. For AF, the second path uses the raw central plane smoothed at two sigma and a two-MAD-deviation cutoff instead of three, only inside the primary open region. Require majority overlap relative to the larger area in at least one adjacent plane. The primary AF path can also recover fine-scale components supported by the rim and axial tests. The original pooled AF signal uses physical Z spacing. No correspondence is inferred beyond the stack ends.

Both paths test the original center plane. At each inner contour pixel the local Sobel gradient must exceed the subsampled field median, the range within a half-wall disk must exceed the calibrated noise proxy, and the local maximum must exceed mean core intensity. More than half the boundary must pass jointly. These are aggregate continuity tests, not proof that every arc has a wall. Sobel and Canny saved maps are independent diagnostics. The method does not trace straight links between edge endpoints.

A distinct core must survive one half-wall disk erosion on C1 or two on AF. The latter requires separation from neighboring wall-scale signal. The disk radius in pixels is the rounded value of three channel sigma divided by pixel pitch, with a one-pixel sampling floor. This is a conservative resolution proxy, not a measured optical PSF. There is no area or shape cutoff. Thin lumens can fail this test. Erosion tests eligibility only. It never shrinks the measured contour. Brightfield sign is reversed relative to fluorescence. Local contrast and calibration do not establish specimen membership.

Inside provisional725/{key}/zNNNN, mask.png codes 0 material hypothesis, 1 supported candidate, 2 unresolved and 3 remaining frame-connected hypothesis. Secondary regions overlay the original topology. A secondary enclosure within primary open signal can be an open channel at another threshold. See route in evidence.csv. Do not equate state 3 with biological exterior. geometry.npz holds labels and closed loops as points and lengths. Objects use the original physical02 measurement conventions, including internal loops in perimeter. Full-field densities are sections/mm². Areas are µm². Occupancy is percent of each field. Sum of planar areas is not 3D surface area.

## Verification and interpretation

The noise tests use exact baseline seeds, rates, native peak and matched images. Noisy and filtered PSNR use the native central plane. The independent check uses OpenCV L2 norm and the square root of the pixel count. Relative errors divide absolute change by the absolute clean value when defined. Empty to empty has undefined IoU and fails eligibility. One empty mask has IoU zero. Loss of all sections yields 100% count and total-area error with positive clean values. Per-instance geometry without a match is undefined. Critical crossings use the first sampled error strictly over 10% in increasing noise order. A blank can mean no observed crossing or insufficient observations. Consult critical.csv. Orientation changes are axial angular differences modulo 180 degrees and centers are displacements in µm. A percentage of an arbitrary image origin or angle reference is not meaningful. These are in matched.csv, separate from the 13 ratio-scale metrics.

Alignment uses inverse right-angle rotation, cropped common translation support and inverse nearest-label resize after intensity downsampling. Scale changes sampling and interpolation. Trials are the same 24 field/region cases and 8 perturbations as 02. Earlier empty-pair values were censored in stress_comparison.csv. Stability comparisons use only jointly defined IoUs, with all gate failures retained. One noise realization per rate cannot establish a universal PSNR cutoff.

The 3D visualization uses the original calibrated 6-connected component graph. The first column samples 03 XY sections at their native Z positions. The second colors enclosed components by ID modulo 20 and identifies sampled large components. The third intersects the largest component with non-frame XY states. The last shows unresolved XY evidence and open non-enclosed signal. These diagnostic views overlap. Displays sample at most 200 points per class per plane. A network may contain exterior. Volumetric component counts and masks remain those of physical02.

## Rerun from the project root

Use the project virtual environment and retain physical02. Use a project copy with empty new output destinations for a fresh run. The scripts resume saved jobs. Existing notebook 15 is skipped by the builder.

~~~powershell
$python = ".\.venv\Scripts\python.exe"
foreach ($s in "full","tests","verify","pair","art","small","audit","compare","depth","book") {
    & $python -B "src\p3_$s.py"
    if ($LASTEXITCODE -ne 0) { throw "Failed at $s" }
}
~~~

The actual run used five full workers. The default is four. The legacy scripts must remain available for imports. Full execution never promotes any mask to approved status.
