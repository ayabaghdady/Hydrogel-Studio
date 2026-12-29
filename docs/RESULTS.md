# Results index

Use [the workflow](PROJECT_WORKFLOW.md) for formulas, acquisition settings and interpretation. The release tree stores Modular outputs. The definitive tree compares frozen alternatives. Earlier tables retain their original protocols.

|Question|Evidence|
|---|---|
|Which planes were processed?|[Coverage by acquisition and method](../results/studio/definitive/coverage.csv) · [Modular plane summaries](../results/studio/release/planes.csv)|
|Where are contours and fitted ellipses?|[12,318 measurements](../results/studio/release/sections.csv) · [Section figure](../results/studio/release/sections.png) · [Archive guide](../results/studio/release/GUIDE.md)|
|What do the five reference fields look like?|[Brightfield](../results/studio/release/C1_Bright/overlay0.jpg) · [DsRed](../results/studio/release/C1_DsRed/overlay0.jpg) · [C2](../results/studio/release/C2_AF555/overlay112.jpg) · [C2bis](../results/studio/release/C2bis_AF555/overlay82.jpg) · [C3](../results/studio/release/C3_AF555/overlay359.jpg)|
|How do classical algorithms compare?|[All classical planes](../results/studio/definitive/classical.csv) · [Object data, gzip](../results/studio/definitive/classical_objects.csv.gz)|
|How well are known shapes recovered?|[Unseen scores](../results/studio/definitive/unseen_scores.csv) · [Examples](../results/studio/definitive/unseen_views.png) · [Impulse curves](../results/studio/definitive/unseen_noise.png)|
|How stable are native detections?|[Native scores](../results/studio/definitive/native_scores.csv) · [PSNR plot](../results/studio/definitive/native_psnr.png) · [Native first crossings](../results/studio/definitive/native_critical.csv) · [Synthetic first crossings](../results/studio/definitive/unseen_critical.csv)|
|Which constraints held?|[Modular gates](../results/modular_audit/gates.csv) · [Transforms](../results/modular_audit/transforms.csv) · [Reflected-domain test](../results/studio/definitive/translation.csv)|
|What was learned?|[CNN training](../results/studio/definitive/training.csv) · [Sparse agreement](../results/studio/definitive/sparse.csv) · RF, Hybrid, Conv and ConvWS rows in the definitive score tables|
|Which components and associations are available?|[Full volume totals](../results/studio/release/volumes.csv) · [C3 tracks](../results/studio/submission/C3_AF555/tracks.csv) · adjacent nodes.csv and edges.csv for each AF555 acquisition|
|Where is the final UI evidence?|[Presentation screenshots](../results/studio/polish/screens/) · [Methods](../results/studio/polish/methods.csv) · [Later Compare investigation](../results/studio/compare85/README.md)|

Each reference overlay has adjacent sectionZ.npz, sectionZ.json and objectsZ.csv files. The label archive contains ordered contour data. Use studio.archive.section_layers after restoring data. The sampled 3D arrays support interactive display. See [external assets](../DATA_SETUP.md) for other native rasters. Older release notes may refer to local checkpoints or legacy UI modules. Use the root launch instructions.
