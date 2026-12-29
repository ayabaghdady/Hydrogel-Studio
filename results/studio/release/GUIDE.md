# Hydrogel Analysis Studio | research workstation

Launch HydrogelStudio.cmd in the project root on Windows. The updated launcher uses the project Python environment. The previous window remains available through python -m studio.app. Dependencies are in studio/requirements.txt. Preserve the existing configuration, CZI names, frozen results and prior model weights.

### Inspect a section

Select Guided analysis, a channel and Z, set impulse percentage and run. Use the linked image panes, wheel zoom, drag pan and Fit. Gain and opacity affect display only. Click the image to identify a section or choose a measurement row to locate it. The clean measured layer is a self-reference. The raw reference shows native counts. The quality legend uses teal for eligible, amber for unresolved and violet for open. The additional partial and spanning layers are determined by one vs multiple image faces. Singleton flags mark potential artifacts and never count as measurements. Use Morphometry for distributions and Validation for run data and charts. Changing settings invalidates inspection until another run.

Advanced research exposes the seed, filters, window controls, independent baselines, candidate models and seven-rate sweep. The window applies only to configurable filters. Local evidence and Map evidence are experimental additions. Recovery and ML recovery are previous routes. The two map experiments use predictions as supporting evidence only. Use Added and Declined on proposal routes. An overlay is not ground truth.

### Inspect a volume

Select AF555, then 3D. A central native ROI contains up to 25 × 384 × 384 voxels. Its local marker-controlled watershed can produce different objects from the full acquisition graph. For complete results select Full stack and Run analysis. This opens a saved clean reconstruction with full-resolution measurements. Navigate XY/XZ/YZ or choose Volume, a layer, Z clip and Render. Drag to rotate and use the wheel to zoom. Material surface is recommended first. The face-connected rendering can occupy most of the viewport. Bracketed paths and possible exterior show context hypotheses. Small structures may disappear in the sampled previews. Clickable measurements use native table records. Only the first 2000 table rows are previewed. Use the CSV for the rest. Exports of full-stack displays are explicitly marked sampled and point to the source directory. Use the reader below for complete labels. Config 1 has no 3D mode.

### Data layout

Each key has inZ.npz with raw and blind-prefiltered counts, sectionZ.npz with lossless encoded labels and contour points, objectsZ.csv, sectionZ.json and overlayZ.jpg. In these names substitute the zero-based integer for Z. The overlays show measured contours in teal, unresolved boundaries in amber and fitted ellipses in pink. Density is per mm², area in µm², center and semi-axes in µm, angle in degrees. sections.csv has unique acquisition/section/instance identifiers.

For volumes, localZ.npy plus graph.npz is the lossless global labeling. Never count local IDs as global objects. The graph LUT maps them into components.csv. Network states are 0 material hypothesis, 1 enclosed simple component, 2 insufficient spatial extent, 3 acquisition-face contact and 4 enclosed branching hypothesis. domainZ.png further divides 3 into remaining ambiguous contact, 5 bracketed open and 6 possible exterior. Values are categorical. chordZ.png holds directional X widths in pixels with zero for censored or absent chords. The sections column in components.csv counts member planar fragments, including multiple fragments per slice. The leading eigenvector is unsigned and unreliable under near-degenerate eigenvalues.

```python
from studio.archive import section_layers, volume_layers
section = section_layers('C1_DsRed', 0)
volume = volume_layers('C3_AF555', 217)
print(section['measured'].shape, volume['global_ids'].shape)
```

### Replay and resume

Use the project root and .venv/Scripts/python.exe with the module switches below. For clean reproduction use a separate copy with empty results/studio/release, retaining its parent and all frozen dependencies. For interrupted production use the same release folder. Place an empty STOP file there to interrupt between work units. Move that marker out before resuming. Never mix modified settings and saved checkpoints.

```text
-m studio.release
-m studio.final_engine
-m studio.final_eval
-m studio.final_scores
-m studio.production read
-m studio.production planes
-m studio.stack_release
-m studio.audit_stack
-m studio.domain
-m studio.verify_release
-m studio.full_probe
-m studio.network_test
-m studio.release_book
-m studio.test_release
-m studio.archive
```

The optional C3 prefetch was used to accelerate Z filtering. The main routine computes the same filter directly. Data are cached by file, so a completed section skips inference. A partially completed graph is rebuilt from its saved local components. The final audit recomputes 64-bit moments and verifies the graph. Use at least 50 GiB free for a new copy of the experiment. Keep the 5 GiB runtime reserve. The full-volume process uses a plane cache, bounded halos and a resident component graph. The graph can grow for more fragmented acquisitions.
