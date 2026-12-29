"""Read-only production checks. Write evidence only to final_verify."""
from studio.production import *
from studio.backend import ROOT
V=OUT/'final_verify';V.mkdir(exist_ok=True)
def coverage():
    release=json.loads((D/'manifest.json').read_text())
    assert all(hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==v for p,v in release.items())
    t=pd.read_csv(D/'sections.csv');planes=pd.read_csv(D/'planes.csv')
    rows=[]
    for k,m in cat.items():
        p=D/k
        assert np.isclose(m.dx,m.dy)
        for z in range(m.Z):
            tab=t[(t.key==k)&(t.z==z)]
            rec=planes[(planes.key==k)&(planes.z==z)].iloc[0]
            paths0=[p/f'{name}{z}.{ext}' for name,ext in [('in','npz'),('section','npz'),('section','json'),('overlay','jpg'),('objects','csv')]]
            assert all(f.stat().st_size for f in paths0)
            with np.load(paths0[1]) as f:
                a=unpack(f,'state')
                assert a.shape==(m.Y,m.X)
                px=np.count_nonzero(a==1)
                assert np.isclose(px/a.size,rec.occupancy) and len(tab)==rec.eligible
                if len(tab):
                    pts=f['points'];n=f['lengths'].astype(int)
                    ends=n.cumsum()
                    assert np.allclose(pts[ends-n],pts[ends-1]) and ends[-1]==len(pts)
                    delta=np.diff(pts[:,1:].astype(float),axis=0)
                    delta[ends[:-1]-1]=0
                    per=np.bincount(pts[:-1,0].astype(int),np.linalg.norm(delta,axis=1)*m.dx)
                    assert np.allclose(per[tab.id.astype(int)],tab.perimeter,atol=.001)
                    assert px==tab.px.sum() and np.allclose(tab.area,tab.px*m.dx**2)
                    assert np.allclose(tab.ellipse,np.pi*tab.a*tab.b) and (tab.a>=tab.b).all() and (tab.b>0).all()
                else: assert px==0
                assert np.isclose(rec.density_mm2,len(tab)*1e6/(a.size*m.dx*m.dy))
            rows.append(dict(key=k,z=z,n=len(tab),px=px,dx=m.dx,dz=m.dz,sha256=hashlib.sha256(paths0[1].read_bytes()).hexdigest()))
        print(k,len(rows),flush=True)
    assert len(rows)==len(planes)==725
    pd.DataFrame(rows).to_csv(V/'coverage.csv',index=False)
if __name__=='__main__':coverage()
