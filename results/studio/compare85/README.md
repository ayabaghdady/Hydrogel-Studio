# Compare Methods verification

C2_AF555 Z85, 2048 × 2048, 0.311962890625 µm/px, peak 65535, seed 42. The archived clean blind Sobel and Watershed masks were matched exactly. Noise generation selects half the pixels at 50%, drawing zero or peak. Some already have the drawn value. Actual intensity changed at 49.15% of center pixels. The two methods received matching three-plane stacks before and after the requested filtering. The classical methods use the center section. Both also retain their internal contrast and smoothing steps when the optional input filter is off.

The prior comparison overlay always displayed the original clean plane under measured IDs. The updated overlay uses the processed input, including noisy input with filtering off. All display stages use identical original-plane percentile limits. Input and post-filter PSNR refer to raw counts, independently recomputed from center-plane MSE. The blind guard changed 47 pixels even without added noise, so post-filter PSNR is finite.

## Evidence

- trace.csv covers 8 method/condition combinations. Hashes cover full stacks. Spatial metrics refer to the central section. Empty-empty overlap is undefined.
- probe.py records the real Sobel barrier, candidate labels, segmentation masks and the exact marker array passed to watershed via read-only observation. The classical Studio response normally has a placeholder marker layer, so that layer cannot diagnose marker absence. NPZ files hold full-resolution blind intermediates.
- sobel.png shows enhanced-width barriers and highlighted pre-eligibility fragments. The original clean image has 135893 Sobel barrier pixels but 4053110 non-barrier pixels still connect to the frame. Of 447 enclosed fragments 57 pass area and none pass the existing core radius. sobel_cores.csv lists the radii.
- watershed.png shows a 512 × 512 detail starting at x604 y1204. Orange marks watershed seeds. Cyan outlines the enclosed mask. Colors distinguish sections independently in each row. parent.csv follows the parent contributing the most measured sections by maximum overlap. Holes count 8-connected enclosed islands of the complement of this parent. No masks were filled for detection.
- The 50% filtered Watershed field has 96.18% region IoU but only 26.43% object F1 relative to its own clean output. Markers rose 5818 to 7205 and the number of contributing parents decreased 17 to 12. This is over-separation evidence, not biological truth. No inference about true pore number or accuracy is supported.
- test_views.py verifies synchronized UI panels against the arrays. Screenshot suffixes 0, 1, 2 and 3 indicate original, noisy, filtered and segmentation overlay. interface.before.txt preserves the prior frontend. All 218 entries in the scientific release manifest remain unchanged.

From project root use .venv\Scripts\python.exe -m results.studio.compare85.probe then the same command with views, parent or test_views in place of probe. Replaying regenerates the diagnostic outputs only.
