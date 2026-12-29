"""Cross-check physical prominence and robustness without tuning against human labels."""
from p2_extra import *
import p2_core as core

def prominence(d):
    method='Watershed'
    e=extra_dir(method,d)
    dest=e/'prominence.csv'
    if dest.exists():return pd.read_csv(dest)
    rows=[]
    for m in catalog().itertuples():
        sig=profile(m)[0]
        sp=(m.dy,m.dx)
        cases=[('crop',bundle(method,d)/'2D'/m.key/'review.npz',sp)]
        if m.key=='C3_AF555':cases.append(('full',e/'context.npz',sp))
        if m.key=='C2bis_AF555':cases.append(('partial',e/'wide'/(m.key+'.npz'),(m.dz,*sp)))
        for kind,p,s in cases:
            with np.load(p) as data:
                support=data['labels']>0
                labels=data['labels']
            dist=distance(support,s)
            base=core.cfg['prominence_sigma']
            try:
                for mult in [1,3,6,12]:
                    core.cfg['prominence_sigma']=mult
                    lab,n=bodies(support,dist,s,sig,True)
                    assert np.array_equal(lab>0,support)
                    rows.append(dict(key=m.key,view=kind,components=nd.label(support)[1],prominence_sigma=mult,
                        prominence_um=sig*mult,seeds=n,ids=lab.max()))
                    if mult==6:
                        compressed(e/(m.key+'_'+kind+'_six.npz'),labels=lab.astype('uint32'))
            finally:core.cfg['prominence_sigma']=base
    write(pd.DataFrame(rows),dest)
    return pd.DataFrame(rows)

def stress(method,d):
    e=extra_dir(method,d)
    dest=e/'extra_stress.csv'
    if dest.exists():return pd.read_csv(dest)
    rows=[]
    m=next(m for m in catalog().itertuples() if m.key=='C2_AF555')
    sig,k,sc,med=profile(m)
    for dim in [2,3]:
        a,t,sp=phantom('connected','base',dim==3)
        for rate in cfg['noise_rates']:
            for seed in cfg['seeds'] if dim==2 else [42]:
                b=corrupt(a,m.peak,rate,seed)
                for kind in ['Raw','Median','Bilateral']:
                    img=pre(b,kind,m.peak,k,sc,med,sig/m.dx) if dim==2 else np.stack([pre(q,kind,m.peak,k,sc,med,sig/m.dx) for q in b])
                    r=adjusted(img,sp,sig,sc/2,method,3)
                    rows.append(dict(method=method,dim=dim,rate=rate,seed=seed,kind=kind,
                        hash_input=hashlib.sha256(img.tobytes()).hexdigest(),**validate(r,t,sp)))
    write(pd.DataFrame(rows),dest)
    return pd.DataFrame(rows)

if __name__=='__main__':
    print(prominence(begin('Watershed')).to_string(index=False),flush=True)
    for m in methods:
        print(m,flush=True)
        stress(m,begin(m))

