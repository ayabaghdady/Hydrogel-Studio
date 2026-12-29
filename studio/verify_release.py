from studio.production import *
from matplotlib.figure import Figure
def verify():
    rows=[];obs=[]
    for k,m in cat.items():
        p=paths(k)
        for z in range(m.Z):
            while not (p/f'section{z}.npz').exists():check();time.sleep(2)
            rec=json.loads((p/f'section{z}.json').read_text())
            t=pd.read_csv(p/f'objects{z}.csv');assert len(t)==rec['eligible']
            with np.load(p/f'section{z}.npz') as f:
                l=unpack(f,'instances');v=unpack(f,'state')
                assert l.shape==(m.Y,m.X) and np.array_equal(l>0,(v==1)|(v==2))
                points=f['points'];n=f['lengths'].astype(int)
                assert len(points)==n.sum() and np.isfinite(points).all()
                assert np.array_equal(points[np.cumsum(n)-n],points[np.cumsum(n)-1])
                assert np.array_equal(np.unique(points[:,0]),t.id.to_numpy())
                if len(t):
                    assert t.px.min()>1 and (t.b>0).all() and (t.a>=t.b).all()
                    assert np.array_equal(t.px,np.bincount(l[v==1])[t.id])
                    assert np.isclose(t.area.sum(),(v==1).sum()*m.dx*m.dy)
                    obs.append(t.assign(key=k,z=z,uid=[f'{k}_{z}_{i}' for i in t.id],status='provisional'))
            assert (p/f'in{z}.npz').stat().st_size>0 and (p/f'overlay{z}.jpg').stat().st_size>0
            rows.append(rec)
        print(k,'checked',flush=True)
    t=pd.concat(obs);assert t.uid.is_unique
    t.to_csv(D/'sections.csv',index=False)
    df=pd.DataFrame(rows);df.to_csv(D/'planes.csv',index=False)
    g=df.groupby('key').agg(planes=('z','size'),eligible=('eligible','sum'),instances=('instances','sum'),empty=('eligible',lambda x:(x==0).sum()),density_mm2=('density_mm2','mean'),occupancy=('occupancy','mean'),runtime=('seconds','sum'))
    g.to_csv(D/'totals.csv');print(g.to_string())
    fig=Figure(figsize=(14,9),layout='constrained')
    for ax,k in zip(fig.subplots(3,2),list(cat)[2:]):
        d=df[df.key==k]
        for w,metric in zip(ax,['eligible','occupancy']):
            w.plot(d.z*cat[k].dz,d[metric],color='#147e79');w.set(title=k+'   '+metric,xlabel='Depth (µm)')
    fig.savefig(D/'depth.png')
if __name__=='__main__':verify()
