"""Additional repeatability and boundary controls. No production monkeypatch."""
from studio.bt_distance import *
from scipy.spatial import cKDTree
def cross():
    rows=[]
    def edt(q,h):
        return (np.maximum(ndi.distance_transform_edt(q)-np.sqrt(.5),0)*h).astype('f')
    fn=types.FunctionType(split.__code__,dict(split.__globals__,core_distance=edt))
    for ix,u in pd.read_csv(B/'regression_rerun_differences.csv').iterrows():
        k=u.key;m=cat[k];p=A/f'sim{u.scene}_{k}';a=np.load(p/'truth.npz')['stack']
        b=noisy(a,m,int(u.rate),int(u.seed))
        assert hashlib.sha256(b.tobytes()).hexdigest()==u['hash']
        h=filtered(b,m,u['mode']);dx,s,r=sampling(m)
        cc,op,v,route,t=region(h,m,mode='raw')
        labs=[]
        for i in range(3):
            y=fn(cc,v,dx,r,s,'final')[0];labs.append(eligible(y,dx,r)[0])
        rows.append(dict(key=k,scene=u.scene,mode=u['mode'],rate=u.rate,seed=u.seed,variants=len(set(sha(l) for l in labs)),count=len(np.unique(labs[0]))-1,previous=u['count_old'],replay=u['count']))
    t=pd.DataFrame(rows);t.to_csv(B/'precision_check.csv',index=False)
    print(t.variants.value_counts())
    rows=[]
    for f in B.glob('*_test.npz'):
        key=f.stem.rsplit('_',2)[0];m=cat[key]
        l=np.load(f)['labels'];tab,curves=morphology(l,m.dx)
        assert np.isfinite(tab[['area','a','b','perimeter','radial_rms']]).all().all() and tab.px.min()>1
        e=np.cumsum(curves['lengths'])
        assert np.array_equal(curves['points'][e-1],curves['points'][e-curves['lengths']])
        tab.to_csv(B/(f.stem+'_morphometry.csv'),index=False)
        np.savez_compressed(B/(f.stem+'_contours.npz'),**curves)
    for k in list(cat)[:2]:
        f=np.load(B/f'{k}_dev.npz')
        for method in ['Modular','Competition','Augment']:
            l=f[method];tab,curves=morphology(l,cat[k].dx)
            np.savez_compressed(B/f'{k}_{method}_contours.npz',**curves)
if __name__=='__main__':cross()
