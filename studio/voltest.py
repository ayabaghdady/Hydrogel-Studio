"""Run from root with python -m studio.voltest"""
from pathlib import Path
import sys,hashlib,json
sys.path.insert(0,'src')
from mod_native import metric,cat,stack
from studio.volume import *
out=Path('results/studio/volume')
out.mkdir(exist_ok=True,parents=True)
def synth(a,s,seed):
    rng=np.random.default_rng(seed)
    z,y,x=np.indices(a.shape)/np.array(a.shape)[:,None,None,None]
    lab=np.zeros_like(a,dtype='i')
    for i,(cz,cy,cx,rz,ry,rx) in enumerate([
        (.5,.22,.21,.23,.11,.11),(.5,.3,.53,.27,.11,.18),(.4,.68,.19,.18,.07,.07),
        (.5,.69,.45,.27,.13,.11),(.5,.69,.65,.27,.13,.11),(.45,.25,.87,.19,.06,.06)],1):
        if i==1:rz=rx*a.shape[-1]*s[-1]/(a.shape[0]*s[0])
        b=((z-cz)/rz)**2+((y-cy)/ry)**2+((x-cx)/rx)**2
        if i==2:b+=.24*np.sin(47*x+15*y)
        lab[b<1]=i
    ch=((x-.89)**2+(y-.7)**2<.042**2)|(((x-.89+.32*(z-.5))**2+(y-.7)**2<.037**2)&(z>.5))|(x*x+(y-.46)**2<.11**2)
    lab[ch]=0
    low,high=np.percentile(a,[10,93])
    v=nd.gaussian_filter(((lab==0)&~ch).astype(float),s[1]/s)
    im=(low+(high-low)*v)*(.8+.34*x)+rng.normal(size=a.shape)*(high-low)*.07
    return im.clip(0,65535).astype('uint16'),lab,ch
def ratio(a,b):return a/b if b else np.nan
def calc(ref,y,s):
    r=metric(ref,y,s[2])
    a,b=ref>0,y>0
    tp=(a&b).sum()
    r.update(voxel_precision=ratio(tp,b.sum()),voxel_recall=ratio(tp,a.sum()),dice=ratio(2*tp,a.sum()+b.sum()),
             volume_error=r.pop('err_occupancy'),surface_error=ratio(abs(surface(a,s)-surface(b,s)),surface(a,s)),
             topology_delta=nd.label(b)[1]-nd.label(a)[1])
    del r['density'],r['err_density']
    if a.any() and b.any():
        aa=a^nd.binary_erosion(a);bb=b^nd.binary_erosion(b)
        r['assd_um']=(nd.distance_transform_edt(~aa,s)[bb].mean()+nd.distance_transform_edt(~bb,s)[aa].mean())/2
    return r
def evaluate(job):
    k,z,kind=job;m=cat[k];s=np.array([m.dz,m.dy,m.dx])
    p=out/(k+'_'+kind);p.mkdir(exist_ok=True)
    if (p/'scores.csv').exists():return
    a=np.load(out/(k+'.npy'))
    idx=list(cat).index(k)
    if kind=='synthetic':
        a,ref,ch=synth(a,s,9201+idx)
        measure(ref,s).to_csv(p/'truth.csv',index=False)
        np.savez_compressed(p/'truth.npz',labels=ref,open=ch)
        por=((ref>0)|ch).mean()
    else:
        d=run(a,s,m.peak);ref=d['labels'];por=d['summary']['porosity']
    rows=[]
    for rate in [0,1,5,10,20,30,50]:
        seed=76100+idx*1000+rate+100*(kind=='synthetic')
        rng=np.random.default_rng(seed)
        u=rng.random(a.shape)
        b=np.where(u<rate/200,0,np.where(u<rate/100,m.peak,a)).astype('uint16')
        def db(v):
            e=np.mean((v.astype(float)-a)**2)
            return 10*np.log10(m.peak**2/e) if e else np.inf
        for mode in ['none','median','blind','gaussian']:
            d=run(b,s,m.peak,mode);y=d['labels'];summ=d['summary']
            if mode=='blind' and rate in [0,5,10]:
                np.savez_compressed(p/f'vol{rate}.npz',raw=b,spacing=s,**{v:d[v] for v in ['labels','open','unresolved','markers','material']})
                d['table'].to_csv(p/f'geometry{rate}.csv',index=False)
            rows.append(dict(key=k,z=z,kind=kind,rate=rate,seed=seed,mode=mode,input_db=db(b),filtered_db=db(d['processed']),porosity_error=ratio(abs(summ['porosity']-por),por),**{**summ,**calc(ref,y,s)}))
    pd.DataFrame(rows).to_csv(p/'scores.csv',index=False)
    print(k,kind,flush=True)
if __name__=='__main__':
    from concurrent.futures import ProcessPoolExecutor
    jobs=[('C2_AF555',112),('C2bis_AF555',82),('C3_AF555',217)]
    sig=hashlib.sha256(Path('studio/volume.py').read_bytes()).hexdigest()
    lock=out/'frozen.txt'
    if not lock.exists():lock.write_text(sig)
    assert lock.read_text()==sig
    for k,z in jobs:
        path=out/(k+'.npy')
        if not path.exists():
            m=cat[k];a=stack(m,z,8)[:,m.Y//2-48:m.Y//2+48,m.X//2-48:m.X//2+48]
            np.save(path,a)
    with ProcessPoolExecutor(2) as pool:list(pool.map(evaluate,[(k,z,t) for k,z in jobs for t in ['synthetic','native']]))
    data=pd.concat([pd.read_csv(p) for p in out.glob('*/scores.csv')])
    data.to_csv(out/'scores.csv',index=False)
    print(data.query("mode=='blind' and rate in [0,5,10]")[['key','kind','rate','ref','count','dice','f1','porosity_error']])

