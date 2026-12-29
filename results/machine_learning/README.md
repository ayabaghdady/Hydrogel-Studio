# Expert annotation protocol

Open annotate.html in a desktop browser from the local folder. The page works offline. Use the native TIFFs for a second look. The displayed PNG uses the field's 0.3–99.9 percentile range. Gain is visual only. Full resolution is 1024 × 1024. Manifest offsets are zero-based XY at the specified channel and Z. No prediction is displayed.

## First review

Start with the paired C1_Bright_0 and C1_DsRed_0 images. Check whether a bright center in transmitted light is the same interior as the dark region inside a fluorescent rim. Trace a clearly identifiable complete body and nearby material if supported. In C2_AF555_0 inspect the central oblong structure and interrupted perimeter. In C2bis_AF555_1 inspect the faint wall. In C3_AF555_0 inspect the long open arcs. Use the other five views for challenging boundaries, irregular shapes and adjacent openings. Truncated structures can stay uncertain. No class must appear in every image.

1. Choose a class, brush size and zoom. Draw directly on the image. Use the scrollbars when zoomed. Toggle the marks to inspect the source. Undo retains twelve strokes.
2. Use 0 for untouched or erased, 1 for confirmed interior, 2 for confirmed material, 3 for confirmed exterior and 4 for ambiguous regions. A low intensity or image edge alone is insufficient to identify exterior. Weakly lit hydrogel is 2 only if confirmed. Leave disputed locations at 4. Classes 0 and 4 are always excluded from training and scoring.
3. For an interior, zero ID means instance undecided. Assign each confirmed complete pore one positive ID across all its strokes. Use distinct IDs only for defensible divisions. Leave open networks at ID zero until a rule is agreed. Note truncation, open channels, borderline necks and uncertainty in the comments. One cannot infer missing volumes from these labels.
4. Save a separate JSON draft for each field. Check Downloads before changing images. Reopen using Resume draft. Keep each expert's drafts separately. The browser does not synchronize files back to the project automatically.
5. Return the drafts and a specimen identity table. A second blinded review and adjudication of disagreements are recommended before acceptance. Sparse scribbles are useful only for training. Evaluation requires fully annotated independent fields, an explicit reviewed extent and complete IDs where instance scoring is intended. Record any IDs cut by the boundary separately.

## Import validation

From the project directory, after replacing the example filename with an actual draft filename, run

```powershell
.\.venv\Scripts\python.exe -B src\hyb_annotations.py ".\review_draft.json"
```

The importer verifies the manifest and source TIFF digest. Draft JSON schema 1 encodes nonzero runs as [row-major start, length, class, ID]. It writes separate pending_review NPZs with arrays classes and instances. The eligible_after_review array identifies potential reviewed pixels only. File import never approves a mask. No predictions are used as training targets.

## Split restrictions

All current patches are development only. Fields can overlap. Keep all modalities, tiles, transformed copies, noise realizations, depths and repeat acquisitions of a specimen together. Both Config 1 channels are paired. Group Config 2, 2bis and 3 conservatively. Until the provenance log establishes independence, quarantine all current data as potentially from one specimen. Obtain separate development, validation and untouched external test specimens before generalization claims. Never partition neighboring pixels or adjacent planes into train and test. Fit normalization, feature selection and model parameters on training data only. Compare model and threshold options only on validation groups. Keep the final test cohort unseen until the model and matching rules are locked.
