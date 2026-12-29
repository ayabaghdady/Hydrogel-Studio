# Distribution audit · Windows x64

The active submission is the Git allowlist. It is intentionally smaller than the working directory. Before cleanup the local inventory occupied 239,649,510,987 bytes including temporary inventory code and excluding Git internals and the environment. The proposed payload is about 540 MiB before Git compression. This is a packaging reduction, not recovered disk space.

## Preservation

- .handoff/before.zip is a CRC-tested checkpoint of source, UI, launcher, notebooks, configuration, annotations, prior requirements and report/research files. Recover into a separate directory and compare before copying. The original CZI and results remain at their native paths. The ZIP does not back them up.
- Six older exploration, preprocessing and validated_v2 records moved to .handoff/archive/notebooks/. All 27 distributed notebooks retain their original bytes. See the [reading order](../notebooks/README.md). Historical code imported by experiments and legacy entry points stays available. Only studio.interface is the current frontend.
- Large historical outputs remain an in-place local archive to preserve dynamic loaders and relative paths. Repeated screenshots, scratch scripts, intermediate predictions, full data arrays and checkpoints are excluded by default. Local test copies live under .handoff/. The draft annotation is provenance only. No scientific evidence was rewritten.
- [Repository hashes](repository.csv) list the payload except that manifest itself. [External hashes](native.csv) cover the four required CZI files. Local .handoff/upload.csv includes the manifest. .handoff/classification.csv records path, size, role and disposition. See local.csv, archived.csv and oversized.csv there for separate inventories. Administrative scratch space and Git metadata are outside the science inventory. Classification uses runtime paths, import reachability, provenance and file type. Identical digest groups cover hashed evidence only. Generated output groups are not proof of byte identity.
- Personal path inventories were excluded. The code and data loader use project-relative paths. Old notebook outputs can contain original paths. Review sharing permissions for the three sparse annotation records before granting access.

## Checks executed

Windows CPython 3.14.8, existing environment, isolated project copies with spaces in the path and the four originals restored. The pinned requirements passed an offline pip dry run and pip check. No fresh package download was tested. The actual command launcher showed 11 pages with a timer to exit. Full GUI checks ran in the initial isolated copy and again after removal of extra research figures and diagnostic caches. The 16-method suite ran on the first isolated copy. The final trim retained all protected files.

- studio.polish_check check passed the 11-page workflow, preview equality across all acquisitions, fullscreen, comparison metrics, selection, paired 10% noise, model output, export, C2 full stack, OpenGL, tracks and presentation. Run only on a disposable checkout, since the suite writes screenshots and reports.
- studio.polish_check methods reproduced all 16 saved C1 DsRed Z0 counts and measured-array hashes against [methods.csv](../results/studio/polish/methods.csv). The Patch CNN export matched its saved mask hash and per-ID pixel counts. An initial assertion used the Modular reference for this CNN export and failed. Correcting the test reference resolved it without modifying outputs.
- Five section archives decoded and matched measurement pixel counts at C1 Bright 0, C1 DsRed 0, C2 112, C2bis 82 and C3 359 with 143, 51, 8, 9 and 11 rows. Native image dimensions agreed. Full-stack previews loaded at ZYX 197×171×171, 144×171×171 and 382×128×128.
- All 218 definitive lock entries and 21,779 pre-cleanup selected file hashes matched. The older polish acceptance frontend digest differs for studio/interface.py, already updated for Compare Methods before packaging. The historical lock was left intact. No training or full-stack recomputation was performed.

## Initial private push

Create an **empty private** GitHub repository named HydrogelStudio, without auto-generated files. Substitute the owner on the first line. Review the staged list against .handoff/upload.csv before committing. Never force-add ignored files.

```powershell
$owner = 'REPLACE_WITH_OWNER'
git add -- .
git diff --cached --stat
git diff --cached --name-only
git commit -m "Share Hydrogel Studio, frozen assets and scientific workflow"
git branch -M main
git remote add origin "https://github.com/$owner/HydrogelStudio.git"
git push -u origin main
```

No remote, commit or push was created during packaging.
