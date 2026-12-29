"""Final cross-file integrity checks. Run from project root."""
from pathlib import Path
import pandas as pd, numpy as np, json, hashlib
r=Path('results/physical02')
def read(name):
    return pd.read_csv(r/(name+'.csv'))
def verify():
    a=read('coverage_flags')
    b=read('morphometry')
    view=json.JSONDecoder().raw_decode((r/'index.html').read_text(encoding='utf8').split('const data=')[1])[0]
    assert len(view)==len(a)==725 and len(set((x['key'],x['z']) for x in view))==725
    assert {(x['key'],x['z'],x['objects']) for x in view}==set(zip(a.key,a.z,a.objects))
    for p in a.path:
        for f in ('overlay.jpg','geometry.npz','objects.csv','evidence.csv','mask.png','done.json'):
            assert (Path(p)/f).exists(),(p,f)
    assert b.uid.is_unique and len(b)==a.objects.sum()
    assert np.isfinite(b['x_um y_um area perimeter a b angle_deg ellipse aspect circularity eccentricity radial_rms'.split()]).all().all()
    for path in [*Path('notebooks').glob('13_Native_725*.ipynb'),*Path('notebooks').glob('14_Stability_noise*.ipynb')]:
        code=[c for c in json.loads(path.read_text(encoding='utf-8-sig'))['cells'] if c['cell_type']=='code']
        assert all(c['execution_count'] and c['outputs'] and not any(o['output_type']=='error' for o in c['outputs']) for c in code)
        print(path,len(code))
    print(read('invariance').groupby(['key','role']).passed.agg(['sum','size']))
    print(b.groupby('source_key').radial_rms.median())
    files=[p for p in r.iterdir() if p.suffix in ('.csv','.png','.html','.json')]+list(Path('src').glob('phys_*.py'))
    (r/'checksums.sha256').write_text(''.join(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+p.as_posix()+'\n' for p in sorted(files)))
    print('verified',len(a),len(b))
if __name__=='__main__':
    verify()
