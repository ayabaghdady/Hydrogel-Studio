# Restoring the acquisition data

Obtain the four original files privately from the project custodian. Copy them unchanged into the following paths under the checkout. Preserve spaces and names. Do not put unrelated CZI files in these folders. C1 contains both channels.

```text
data/raw/Config 1/PHOTO2 - echantillon-03-01-5x.czi
data/raw/Config 2/Gel-03-echan3-02.czi
data/raw/Config 2bis/Gel-03-echan3-02bis.czi
data/raw/Config 3/Gel-03-echan3-01.czi
```

The [transfer manifest](docs/native.csv) gives exact sizes and SHA-256. From the root run `python tools/verify_assets.py --code-only` before data transfer and `python tools/verify_assets.py` afterwards. The verifier uses Python's standard library. If a check fails, compare with the manifest, restore from the owner into a clean checkout and retry. Never edit a scientific lock to make verification pass.

## Optional archives

The app includes pretrained weights, five representative section packs, 2D summaries, 3D display arrays, component and tracking tables. Full-resolution archived labels for arbitrary planes and experimental inputs are external. For complete archive access copy the original **results/studio/release/** tree including graph.npz, local and in arrays, domain layers, per-plane sections, overlays and tables. For full association rasters add **results/studio/submission/**. For classical per-plane labels add **results/studio/definitive/classical/**. Keep relative paths. For exact notebook replay request the corresponding versioned results trees or a mirror of results/, data/processed/ and data/raw/ including XML and JPEG context files. The original workspace is over 220 GiB excluding Python. Rendered images cannot substitute for native data.

The owner can transfer the optional trees on university storage together with the local .handoff/local.csv size inventory. Copy into a separate checkout with no personal results. For example, in PowerShell with the restored project mirror mounted as X:\Hydrogel, use

```powershell
robocopy X:\Hydrogel\results\studio\release .\results\studio\release /E /XC /XN /XO
if ($LASTEXITCODE -ge 8) { throw "Archive copy failed" }
python tools/verify_assets.py
```

This skips existing files. The verifier covers the Git payload and original CZI files only. Check optional transfer hashes separately with the provider. Legacy path inventories and execution outputs describe their original machine and are not installation settings.
