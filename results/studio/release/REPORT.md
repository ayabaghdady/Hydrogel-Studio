# Hydrogel Analysis Studio | final research release

**Complete computational coverage. Quantitative biological acceptance withheld.** All native section and stack results are provisional. The full-field recommendation remains Modular for sections and global face connectivity for network research. Neither produces a verified number of biological pores. [Operation and reproduction](GUIDE.md) · [Frozen tests](freeze.json) · [Implementation hashes](manifest.json)

## 1. Native coverage

[All plane records](planes.csv) · [Individual measurements](sections.csv) · [Depth profiles](depth.png) · [Volume summary](volumes.csv)

|Acquisition|Planes|Section IDs|Eligible sections|Empty planes|Mean density /mm²|Mean occupancy|
|---|---:|---:|---:|---:|---:|---:|
|[Brightfield](C1_Bright/overlay0.jpg)|1|478|143|0|23.53|26.08%|
|[DsRed](C1_DsRed/overlay0.jpg)|1|126|51|0|8.39|16.70%|
|[C2](C2_AF555/overlay124.jpg)|197|13037|3341|0|41.55|13.87%|
|[C2bis](C2bis_AF555/overlay104.jpg)|144|3131|1261|5|21.45|15.82%|
|[C3](C3_AF555/overlay245.jpg)|382|62449|7522|0|192.96|22.40%|

All 725 measured-mask, contour, calibration and ID checks passed. There are 12,318 measurement rows. Repeated sections through the same void are separate records. The C2bis Z0–4 empty results remain in the denominator. The available full-frame area, not verified specimen area, defines density and occupancy. The two planar C1 views are paired.

### Failure attribution

[DsRed decision table](dsred.csv) · [Spatial audit](dsred.png) · [Map audit](map_audit.csv)

The earlier ML recovery archive had 127 candidate IDs and 52 eligible IDs. Exactly 75 failed the 9.458 µm clearance requirement and none were removed by the subsequent fit guard. Those 75 cover 9,066 pixels. They remain unresolved. Modular gives 126 and 51 because it omits the additional B7 proposal. In the new synthetic map audit two missed DsRed regions and one C2bis region had no overlap despite high interior and boundary scores. A touching DsRed target had partial overlap but failed matching. A C3 target intersected four significant fragments. This implicates reconstruction and separation, not solely the classifier. Higher map scores are insufficient to establish correct topology.

B7 remains a plausible added interior. B8 is a likely junction. B9–B10 remain ambiguous wall structures. B11 may be a cavity. None was converted to truth. Earlier paired sparse labels remain development evidence only. No unreviewed region was used as background. No new classifier training was justified. The [previous addition gallery](../recovery/C3_additions.png) and [sparse agreement](../../detection_audit/sparse.csv) retain their original scope.

## 2. Bounded correction and controlled evaluation

[1,586 trial records](validation.csv) · [Scores](scores.csv) · [Method curves](methods.png) · [Full-field stress test](full_probe.csv)

Native depth and intensity calibration were retained. Operational selection uses rail contamination, calibrated smoothing, native vs relative intensity thresholds and weighted adjacent-plane evidence. The alternative route tests a second local contrast scale, independent enclosure, physical clearance and Sobel/Canny rim evidence. A paired version additionally tests prior learned interior and rim support. Neither inserts synthetic closures across an opening. Existing fixed preprocessing controls remain available. No injected rate or clean reference enters the operational detector.

The frozen evaluation used one new generated geometry draw per acquisition, seed base 829711, contrast stratum 0, with shared simulator assumptions and native texture sources. For each of six nonzero rates, two matched seeds were used. Clean appears once. Generated shapes are unseen draws, not independent specimens. The prior 15-scene set trained earlier models and was not reused as a fresh score. C1 is a previously studied paired field. The AF555 centers are within known stacks. There is no independent specimen test. Crop and volume tests share underlying acquisitions and must not be pooled as independent evidence.

|Generated clean output|TP / FP / FN|Precision|Recall|Object F1|Mean IoU|Mean absolute area error|
|---|---|---:|---:|---:|---:|---:|
|Modular|50 / 0 / 5|100%|90.91%|95.24%|85.55%|13.42%|
|Local evidence|51 / 0 / 4|100%|92.73%|96.23%|86.79%|11.99%|
|Map evidence|50 / 0 / 5|100%|90.91%|95.24%|85.55%|13.42%|

The extra classical match occurred in DsRed. Filtering that proposal with learned maps lost the gain. No new false positives were observed for those two additions on clean generated data. The blind Modular boundary F1 was only 48.25%. A high object score does not guarantee precise contours. Local evidence remains experimental because only one additional clean target matched and full native count stability did not improve. Sobel, Canny, Otsu, Watershed, previous RF, Semi2, hybrid, Physical02/03 and Recovery ran on the matched blind synthetic draw. Paired raw and blind trials cover the three final alternatives. See the [earlier complete classical and ML raw/median study](../../detection_audit/consolidated/metrics.csv) separately.

The 320 px native crops contained zero clean measurable Modular sections. They cannot establish accuracy or robust counts. The supplementary five full planes at 10% and seeds 202000/202001 returned mean object F1 91.55%, mask IoU 96.86% and count error 13.55% for both Modular and Local. C3 Z245 measured 3 clean, then 6 and 3. Both noisy runs scored object F1 66.67%. Cropping, denominator effects and noise realization matter. The earlier 11-field gate remains 5/11. Translation and scale issues remain documented in the [unchanged reference transforms](../../modular_audit/transforms.csv).

## 3. Genuine XYZ reconstruction

|Acquisition|Voxels|Simple enclosed candidates|Internal branching components|Unresolved|Face contact|All low signal|Enclosed union / field|
|---|---:|---:|---:|---:|---:|---:|---:|
|[C2](C2_AF555.png)|826277888|2456|90|49270|974|76.93%|0.0159%|
|[C2bis](C2bis_AF555.png)|603979776|1970|94|75090|935|80.52%|0.0356%|
|[C3](C3_AF555.png)|1602224128|26170|2421|251979|3466|82.37%|0.0686%|

The 3,032,481,792 voxels are stored as calibrated native XY slices with one global identity lookup per stack. Component tables are [C2](C2_AF555/components.csv), [C2bis](C2bis_AF555/components.csv) and [C3](C3_AF555/components.csv). The sum of eligible simple-component volumes is 1,449.04, 6,707.72 and 2,866.66 µm³ respectively. Enclosed union includes unresolved and branching voxels. Extensive face connectivity prevents reliable specimen porosity estimation.

After planar blind filtering, overlapping Z halos implement a physical Gaussian sigma of one lateral sample. The threshold is the lower of global Otsu and median plus three scaled MADs on rounded smoothed counts. Native Gaussian sampling is not an optical resolution estimate. C2bis has 2.95 µm steps and the axial Gaussian reduces to one plane. Adjacency remains fully three dimensional. Four-connected slices joined across matching Z contacts reproduce six-connectivity. A component meeting any acquisition face is separately tracked. Internal components must span multiple samples in each axis. A planar fragment with multiple axial neighbors flags a possible branch. This does not establish capillary identity. No marker splitting is imposed on the complete network.

The domain check asks whether material lies on both sides along each coordinate axis. Open space bracketed on all axes is a possible internal channel. No supported axis suggests possible exterior. Other face-connected space is ambiguous. A global line can cross unrelated walls, so this is not a verified specimen mask. Exposed voxel faces estimate surface including truncation caps. Volume moment eigenvectors and anisotropy use calibrated covariance with within-voxel variance. X chord length is a directional thickness proxy only. No isotropic thickness or path tortuosity is claimed.

**Computational checks.** All 156 small matched whole-array versus graph cases had equivalent partitions. Independent central 21 × 512 × 512 blocks yielded 279, 593 and 1781 components respectively and zero internal seam splits. Global labels can join cut fragments outside the block. Global masks were verified against thresholded signal for every plane. An integer overflow in the first second-moment pass was fixed by recomputing all component tables using floating-point moments. Finite anisotropy and unchanged graph IDs were asserted. Native staging took 58 seconds. The main 2D worker took 468 seconds including skips of separately processed C3 high planes. Stack stages took 227, 101 and 173 seconds with concurrent preprocessing, followed by geometry audits of 13, 12 and 16 seconds. Peak worker working sets reached 691 MiB for planar processing and 469 MiB for the stack command. These are per-process measurements, not combined RAM. Release storage was about 30.14 GiB.

## 4. Robustness and acceptance

[Network trials](network_test.csv) · [Network crossings](network_critical.csv) · [Section and ROI crossings](critical.csv) · [Error plots](psnr.png)

Full native acquisitions were processed clean. Perturbations cover representative fields and real 19 × 96 × 96 subvolumes, not every full stack. All seven rates include raw and blind variants. The separate ROI watershed and whole-network connected-component rule must not be conflated. The network benchmark pools all enclosed multi-axis components before branch flags. Synthetic closed-space Dice averaged 97.76% clean, while component F1 was 72.73% because linked targets remain connected. At 10% native network probes averaged 94.95% total-space IoU but only 51.38% eligible Dice across defined cases. Full-stack segmentation is a connectivity map, not reliable individual 3D pore counting.

Object matches require one-to-one IoU at least 0.5. Split and merge diagnostics require multiple overlaps spanning 10% of the smaller structure. Masks use binary union, areas and counts use absolute relative errors. Empty denominators remain unavailable. Scores pool object counts, while mask means exclude undefined cases. PSNR uses the native 4095 or 65535 peak and the central plane or entire volume. Critical tables give first error strictly above 10% per metric, repeat and channel with baseline, recovery and missing flags. For generated clean DsRed the Modular count already exceeded 10% error. C2 first crossed at 50% in both repeats near 6.56 dB. Brightfield crossed at 20% in one repeat only. A single global critical PSNR would be misleading.

## 5. Requirements matrix

No professor-issued PDF was found in the accessible project files. Requirements below follow the supplied assignment. Formal professor-document compliance is unverified.

|Phase|Result|Limit|
|---|---|---|
|1 Diagnostic audit|Completed for saved cases|Visual opinions remain provisional|
|2 Adaptive preprocessing|Implemented|No general biological optimum established|
|3 Separate detection and eligibility|Implemented|Weak gaps, false splits and open-channel identity unresolved|
|4 ML contribution|Evaluated, not promoted|Map veto lost one generated hit. No new network training|
|5 Complete XYZ processing|3/3 computationally complete|Uncertain exterior, directional thickness only|
|6 Validation|Bounded tests completed|No independent native accuracy, limited repeated cases|
|7 Engineering acceptance|Failed|Native 10% count target missed and 3D component F1 low|
|8 Native release|725/725 and three complete volumes|Research only|
|9 Workstation|Implemented and live tested|Sampled interactive 3D previews, table row preview limit|
|10 Delivery|Source, execution data, notebooks and guide delivered|No claim of production acceptance|

[User guide](GUIDE.md) · [Live desktop checks](final_ui.log) · [Full-stack rendering](surface.png) · [Orthogonal views](orthogonal.png) · [Measurements](table.png) · [Validation](scores_view.png)
