# Hydrogel Studio

Desktop microscopy workstation for exploring hydrogel pore sections, comparing detectors and inspecting calibrated 3D structure. This private teaching repository contains the working Qt frontend, frozen inference assets and selected research evidence. **Use Modular with blind filtering** for the production workflow. Measurements remain provisional.

![Studio](results/studio/polish/screens/detection_small.jpg)

## Start on Windows x64

Use CPython 3.14.8 and a graphics driver with OpenGL support. From the repository root in PowerShell, after [restoring the four native files](DATA_SETUP.md), run

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe tools\verify_assets.py
.\HydrogelStudio.cmd
```

Equivalent entry point is `python -m studio.interface` in the activated environment. No private directory, model download or training step is needed. The pinned Windows environment was exercised on an isolated project copy. Other platforms and package availability from a fresh online install remain unverified.

1. Choose C1 DsRed Z0, Modular, blind, zero added noise. Run Detection. Expect 51 measured sections in the frozen environment. Inspect partial and unresolved layers separately.
2. Compare Sobel, Canny, Otsu and Watershed on the same field. In Compare Methods switch between original, noisy, filtered and overlay views. Compare the same seed and filter. Experimental choices include Random Forest, RF hybrid, Patch CNN and Patch CNN with watershed.
3. Select a row in Morphometry. Export to a new folder. For 3D select C2 AF555 Z112 and Full stack. The preview is sampled, the measurements come from native tables.

## Reading the evidence

Modular recorded 12,318 measured plane sections over 725 planes. Repeated sections can belong to the same physical structure. In the definitive pooled unseen synthetic benchmark, clean auto F1 was 88.68% and region IoU was 81.41%. Native 10% impulse auto F1 of 97.09% measures repeatability against clean predictions. Independent biological accuracy is unknown.

- [Workflow, equations and comparison](docs/PROJECT_WORKFLOW.md)
- [Reading order and execution status](notebooks/README.md)
- [Results and protocol index](docs/RESULTS.md)
- [Transfer and integrity checks](DATA_SETUP.md)
- [Cleanup and tests](docs/HANDOFF.md)

## Directory guide

```text
HydrogelStudio.cmd       Windows entry point
studio/                  interface.py, backend.py, production and verification modules
src/                     scientific implementations and experiments
configs/                 versioned experiment parameters
data/annotations/        sparse review records, restricted to the private group
data/raw/                externally supplied originals
notebooks/               numbered research records and reading guide
results/                 pinned assets and selected evidence
  studio/definitive/     controlled comparison and calibration locks
  studio/release/        Modular measurements and sampled volumes
  studio/submission/     section associations
docs/                    protocols, indexes and manifests
tools/                   read-only verification
```

The root allowlist excludes new result files by default. Keep the repository private. Executed notebook outputs may show original workstation paths. Raw data and annotation redistribution require permission. Run historical scripts only in disposable copies with the relevant archives restored.
