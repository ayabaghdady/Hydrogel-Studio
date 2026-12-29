"""Read back compressed masks, check measurement identities and closed-loop lengths."""
from pathlib import Path
import numpy as np,pandas as pd,hashlib,json,time
R=Path('results/studio');F=R/'definitive';D=R/'release'
def verify():
    cov=pd.read_csv(R/'final_verify/coverage.csv')
    rows=[];tabs=[]
    for r in cov.itertuples():
        p=F/'classical'/r.key/str(r.z)
        for _ in range(360):
            if (p/'done.json').exists():break
            time.sleep(2)
        jobs=json.loads((p/'done.json').read_text())
        assert len(jobs)==4
        for q in jobs:
            name=q['method']
            with np.load(p/(name+'.npz')) as f:
                a=f['measured']
                assert hashlib.sha256(a.tobytes()).hexdigest()==q['sha256']
                assert np.isclose((a>0).mean(),q['occupancy'])
                assert np.isclose(q['density_mm2'],q['count']*1e6/(a.size*r.dx**2))
                assert np.isclose(q['area_um2'],np.count_nonzero(a)*r.dx**2)
                if q['count']:
                    t=pd.read_csv(p/(name+'.csv'))
                    assert len(t)==q['count'] and np.isclose(t.area.sum(),q['area_um2'])
                    assert np.allclose(t.area,np.bincount(a.ravel())[t.id.astype(int)]*r.dx**2)
                    assert np.allclose(t.ellipse,np.pi*t.a*t.b)
                    pts=f['points'];n=f['lengths'].astype(int);ends=n.cumsum()
                    assert np.allclose(pts[ends-n],pts[ends-1]) and ends[-1]==len(pts)
                    delta=np.diff(pts[:,1:].astype(float),axis=0);delta[ends[:-1]-1]=0
                    per=np.bincount(pts[:-1,0].astype(int),np.linalg.norm(delta,axis=1)*r.dx)
                    assert np.allclose(per[t.id.astype(int)],t.perimeter)
                    tabs.append(t.assign(key=r.key,z=r.z,method=name))
                rows.append(q)
        if r.Index%100==0:print(r.Index,flush=True)
    t=pd.DataFrame(rows)
    assert len(t)==2900 and not t.duplicated(['key','method','z']).any()
    pd.concat(tabs).to_csv(F/'classical_objects.csv.gz',index=False)
    m=pd.read_csv(D/'planes.csv').rename(columns={'eligible':'count'}).assign(method='Modular')
    u=pd.concat([t,m])
    table=u.groupby(['key','method']).agg(planes=('count','size'),sections=('count','sum'),empty=('count',lambda x:(x==0).sum()),mean_occupancy=('occupancy','mean'),mean_density_mm2=('density_mm2','mean'))
    table.to_csv(F/'coverage.csv');print(table)
if __name__=='__main__':verify()
