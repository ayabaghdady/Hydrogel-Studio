"""Paired geometry for shared detections. No new eligibility criteria."""
from final_full import *
def paired():
    rows=[];meta=[]
    for p in (F/'holdout').iterdir():
        with np.load(p/'truth.npz') as data:
            st=data['st'];gt=data['labels'];part=data['partial'];ext=data['exterior']
        assert set(np.unique(gt))==set(range(12)) and not ((gt>0)&(part|ext)).any()
        k=p.name.rsplit('_',1)[0];m=cat[k]
        ref=measure(gt,m.dx)[1]
        with np.load(p/'clean.npz') as data:
            for name in ['Adaptive','Watershed','Otsu']:
                pred=data[name];t=measure(pred,m.dx)[1]
                for i,j in assign(*overlap(gt,pred)[:3],.5):
                    a,b=ref.loc[i],t.loc[j]
                    d=dict(case=p.name,key=k,id=i,pred=j,method=name,center_um=np.hypot(a.x_um-b.x_um,a.y_um-b.y_um),ecc_abs=abs(a.eccentricity-b.eccentricity),rms_abs=abs(a.radial_rms-b.radial_rms))
                    for f in ['area','perimeter','a','b','ellipse','aspect','circularity']:d[f]=abs(1-b[f]/a[f])
                    rows.append(d)
            assert np.array_equal(data['Adaptive'],prediction(st,m))
        i=int(p.name[-1]);j=list(cat).index(k)
        assert not any(np.array_equal(gt,np.load(directory((j,-z))/'case.npz')['truth']) for z in range(1,4))
        for r in rates:
            for rep in range(3 if r else 1):
                seed0=policy['seed']+10000+j*1000+i*100+rep*10+rates.index(r)
                a=noisy(st,m,r,seed0);b=np.stack([clean(v,m,'auto') for v in a])
                mid=len(st)//2
                mse=cv2.norm(st[mid],b[mid],cv2.NORM_L2)/np.sqrt(st[mid].size)
                direct=20*np.log10(float(m.peak)/mse) if mse else np.inf
                meta.append(dict(case=p.name,rate=r,rep=rep,seed=seed0,changed=(b!=a).mean(),direct_db=direct))
    d=pd.DataFrame(rows);d.to_csv(F/'geometry_clean.csv',index=False)
    ab=d[d.method!='Otsu'].copy()
    ab=ab[ab.duplicated(['case','id'],keep=False)]
    out=ab.groupby('method').mean(numeric_only=True);out['n']=ab.groupby('method').size()
    out.to_csv(F/'paired_geometry.csv');print(out.round(4).to_string())
    v=pd.DataFrame(meta);v.to_csv(F/'filter_check.csv',index=False)
    s=pd.read_csv(F/'holdout.csv').query("mode=='auto'")
    t=v.merge(s,on=['case','rate','rep'],validate='one_to_one')
    assert len(t)==285
    np.testing.assert_allclose(t.db,t.direct_db,atol=1e-8)
    print(v.groupby('rate').changed.mean())
if __name__=='__main__':paired()
