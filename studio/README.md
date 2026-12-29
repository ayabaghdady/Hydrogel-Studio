# Hydrogel Analysis Studio
## 2D & 3D Pore Intelligence

Experimental Windows desktop analysis. Double-click **HydrogelStudio.cmd** in the project root. Keep the existing data, configs, frozen results and src directories together. Use a display with OpenGL support. This launcher uses the project environment, not a standalone distribution.

### Operation

1. Quick analysis hides research controls. Choose the channel and Z, then Run analysis. The source fields show pending settings. The results line names the last completed run. Acquisition indices start at zero. Modular is the recommended 2D reference. C1 is strictly planar. AF555 uses neighboring planes where available, with endpoint replication in the desktop backend.
2. Zoom with the wheel and drag to pan. Click the microscopy view to inspect native counts and identify a structure. Gain adjusts display only. Switch the right layer between raw processing stages, parent regions, markers, contours, candidate instances, quality and ellipse fits. The Quality layer uses teal for measurable, amber for unresolved and violet for frame-connected. Dark residuals indicate a material hypothesis. No exterior or pore identity is biologically confirmed.
3. For paired comparisons run a second method at the same Z and use Previous instances on the left. Retain the same seed, filter and noise level. For classical methods markers are unavailable. Sobel and Canny boundaries are gradient evidence. Other boundary displays follow label interfaces. Physical02 and classical methods use their own reconstruction followed by the common measurement guard. For the ML candidate layer black means unscored. Violet to yellow encodes increasing candidate acceptance score. Uncertainty peaks at the classifier midpoint.
4. Advanced research allows filter selection. Odd windows in pixels apply to Gaussian, mean, median and bilateral. CLAHE uses the value as the tile grid count. Blind and volume settings are fixed. Preprocessing is applied before detector-specific smoothing. The unfiltered option disables only the impulse prefilter. Do not equate processed display gain with physical calibration.
5. For AF555 select 3D ROI and run. The desktop uses a native central 384 × 384 window and up to 25 adjacent slices centered at the chosen Z. Navigate XY, XZ and YZ, then Volume → Material or Frame connected → Render. Re-render after changing opacity or clipping. Rotate by dragging, zoom with the wheel, pan with Ctrl and drag. A blank instances view may represent no enclosed bodies. Check the frame-connected layer. A larger ROI changes topology. The validation studies use different documented windows.
6. Morphometry lists eligible structures. Click a row to locate a section or object. Use the distribution selector for raw signal, orientation or a measurement. Planar axes a,b are semi-axes in µm, area and ellipse are µm², orientation degrees, density per mm². Volume coordinates are ROI-local µm. Add the run offsets in pixels times the corresponding spacing for acquisition coordinates. Porosity is a thresholded fraction of the window including open paths.
7. Run a single contamination setting or Sweep for 0/1/5/10/20/30/50%. Desktop stability uses the same filter on the clean and corrupted images. The research CSVs instead use the clean blind reference. A sweep retains the final arrays and all summary rows. Stop is cooperative between processing steps. Validation shows current run statistics and archived tables, with a 2000-row preview. Use Open plot for paired comparisons, measurement error plots and truth overlays.
8. Export results writes the current viewport, distribution and run CSV plus a unique nested run directory. Open report.html there. layers.npz contains native, noisy, processed, labels, states and references. Load with numpy.load and allow_pickle=False. OBJ is the union of eligible bodies when present. CSV and run.json carry measurements, units, seed, calibration and source hashes. Keep these records with the experimental warning.

### Environment and replay

From project root on Windows using the existing Python 3.14 environment, run the following. First command is only required when dependencies are missing. Use a project copy for experiment replay. Studio results include frozen files and use per-case caches. Keep original results and source bytes intact.

```powershell
.venv\Scripts\python.exe -m pip install -r studio/requirements.txt
.venv\Scripts\python.exe -m studio.app
```

For reproducibility use the same interpreter for each line below. Preserve the existing historical project artifacts. To recompute without Studio caches use a separate copy with an initially empty results/studio and a tests subfolder. The original ML packages, Phase 1 and frozen modular outputs are required.

```text
-m studio.verify
studio/science_train.py
studio/science_eval.py
studio/science_full.py
studio/science_report.py
-m studio.paired
-m studio.voltest
-m studio.volreview
-m studio.checks
-m studio.test_app
-m studio.figures
-m studio.books
```

### Architecture

app.py owns Qt navigation, linked PyQtGraph panels, OpenGL volume textures, Matplotlib charts and a cooperative QThread worker. backend.py owns the method registry, bounded three-plane immutable read cache, validated input settings, calibrated dispatch, result schema and exports. The table and summary are separate from spatial arrays. All processing arrays are YX or ZYX. science.py reuses the frozen modular detector and adds conditional island recovery plus an optional five-feature candidate classifier. volume.py uses physical distances and true 3D connectivity. Test, benchmarking and notebook modules run separately. No production queue is enabled.

A running calculation may finish its current kernel before cancellation. The 16-million-voxel volume guard bounds a single request. RAM also depends on reference and display buffers. The interactive app supports the project CZI catalog, not arbitrary external acquisitions. Screenshots and exports are in results/studio/tests. See the [acceptance report](../results/studio/REPORT.md).
