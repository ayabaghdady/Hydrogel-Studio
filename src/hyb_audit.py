"""Read original metadata and audit provenance before generating new evidence."""
from pathlib import Path
import numpy as np,pandas as pd,cv2,json,hashlib,sys,os
import phase1_v3 as v,seg_v4 as core
from scipy import ndimage as nd
import tifffile
root=v.ROOT
ML=root/'results/machine_learning'
H=root/'results/hybrid_segmentation'
cfg=json.loads((root/'configs/hybrid_review.json').read_text(encoding='utf-8-sig'))
params=json.loads((root/'results/native_adapt/locked.json').read_text())
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def stamp(d,name,files):
    path=d/(name+'.json');tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps({f.relative_to(root).as_posix():sha(f) for f in files},indent=2))
    tmp.replace(path)
def audit():
    ML.mkdir(exist_ok=True);H.mkdir(exist_ok=True)
    cat=v.catalog()
    ref=pd.read_csv(v.OUT/'exploration/acquisition.csv')
    assert list(cat.xml_sha256)==list(ref.xml_sha256)
    for m in cat.itertuples():
        assert not tifffile.imread(root/'results/v4_review/manual'/(m.key+'_unmarked.tif')).any()
    # Inventory annotations without inferring approval or modifying any input.
    out=ML/'editor_v2'/'audit'
    out.mkdir(exist_ok=True,parents=True)
    records=[]
    for f in (root/'data/annotations').rglob('*'):
        if f.is_file():
            records.append(dict(path=f.relative_to(root).as_posix(),sha=sha(f),bytes=f.stat().st_size))
    (out/'annotations.json').write_text(json.dumps(records,indent=2))
    cat.to_csv(out/'acquisition.csv',index=False)
    planes=pd.read_csv(v.OUT/'exploration/planes.csv')
    planes.groupby('key').agg({'p99':['min','median','max'],'saturation_pct':'max','contrast':'median'}).to_csv(out/'depth.csv')
    prior=[*root.glob('notebooks/*.ipynb'),*root.glob('src/*.py'),*root.glob('configs/*.json'),*root.glob('results/*/index.html'),root/'results/native_adapt/complete.json',v.OUT/'preprocessing/filters.csv',v.OUT/'exploration/planes.csv']
    stamp(out,'audit',[out/'annotations.json',out/'acquisition.csv',out/'depth.csv',*prior])
    print('XML verified',len(cat),len(planes),len(prior),cv2.__version__,hasattr(getattr(cv2,'ml',None),'RTrees_create'))
if __name__=='__main__':audit()


