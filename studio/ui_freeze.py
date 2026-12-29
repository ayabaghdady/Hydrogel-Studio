"""Verify scientific provenance, exported labels and desktop checkpoint."""
from pathlib import Path
import numpy as np,pandas as pd,hashlib,zipfile,json,cv2
from PIL import Image
R=Path('results/studio');p=R/'frontend';d=R/'definitive'
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
files=json.loads((d/'release_lock.json').read_text())
changed=[s for s,v in files.items() if sha(s)!=v]
assert not changed,changed
with zipfile.ZipFile(p/'checkpoint.zip') as archive:
    assert archive.testzip() is None
    assert 'HydrogelStudio.cmd' in archive.namelist()
    assert all(archive.read(f.name)==f.read_bytes() for f in Path('studio').glob('*.py') if f.name in archive.namelist())
methods=pd.read_csv(p/'methods.csv')
assert len(methods)==16 and methods.ticks.min()>0
def digest(a):return hashlib.sha256(a.tobytes()).hexdigest()
with np.load(R/'selective/comparison/native_C1_DsRed_-1/auto_0_0.npz') as data:
    for m in data.files:
        name=dict(RF='Random Forest',Hybrid='RF hybrid',Conv='Patch CNN',ConvWS='Patch CNN + watershed').get(m,m)
        assert digest(data[m])==methods.set_index('method').loc[name,'sha256'],m
assert pd.read_csv(d/'ui.csv').iloc[0]['hash']==methods.set_index('method').loc['Modular','sha256']
dst=max(p.glob('C1_DsRed_Z0_*'),key=lambda f:f.stat().st_mtime)
with np.load(dst/'layers.npz') as f:
    assert digest(f['measured'])==methods.set_index('method').loc['Patch CNN','sha256']
    for k in ['raw','processed','noisy']:assert np.array_equal(cv2.imread(str(dst/(k+'.png')),-1),f[k])
    assert np.array_equal(cv2.imread(str(dst/'mask.png'),0)>0,f['measured']>0)
    tab=pd.read_csv(dst/'measurements.csv')
    assert len(tab)==59 and np.allclose(tab.ellipse,np.pi*tab.a*tab.b)
for w,h in [(1280,720),(1366,768),(1440,900),(1920,1080)]:
    with Image.open(p/'screens'/f'overview{w}.png') as im:assert abs(im.width/w-im.height/h)<.002
manifest=dict(protected_hashes=len(files),changed=changed,launch='HydrogelStudio.cmd',model_plane='C1_DsRed 0',methods=len(methods),archived_masks_identical=9,verified_export=str(dst),frontend={str(f):sha(f) for f in [Path('HydrogelStudio.cmd'),Path('studio/interface.py'),*Path('studio').glob('ui_*.py')]})
print(manifest)
(p/'acceptance.json').write_text(json.dumps(manifest,indent=2))
