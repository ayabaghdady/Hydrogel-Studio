"""Known synthetic targets and paired native stability stress tests."""
from p2_data import *
shapes=['circle','ellipse','elongated','irregular','touching','connected']
transforms=['base','rotate','translate','scale','illumination','contrast','gaussian','poisson','reverse','filled']
def phantom(shape,condition,volume=False,seed=42):
    # Analytic objects on a physical grid. Two lobes retain separate IDs.
    step=.311962890625
    sp=(.62,step,step) if volume else (step,step)
    size=(33,96,96) if volume else (128,128)
    axes=np.ogrid[tuple(slice(0,n) for n in size)]
    y,x=[(a-(n-1)/2)*s for a,n,s in zip(axes[-2:],size[-2:],sp[-2:])]
    z=(axes[0]-16)*sp[0] if volume else 0
    if condition=='translate':x=x-2.2;y=y+1.6
    angle=.61 if condition=='rotate' else 0
    scale=(.78 if condition=='scale' else 1)*(.78 if volume else 1)
    u=(x*np.cos(angle)+y*np.sin(angle))/scale
    w=(y*np.cos(angle)-x*np.sin(angle))/scale
    t=z/scale
    if shape in ('circle','ellipse','elongated'):
        rx,ry={'circle':(8,8),'ellipse':(11,6),'elongated':(13,3)}[shape]
        mask=(u/rx)**2+(w/ry)**2+(t/7)**2<=1
    elif shape=='irregular':
        mask=u*u+w*w+t*t<= (8+1.5*np.sin(5*np.arctan2(w,u)))**2
    else:
        sep=5.8 if shape=='touching' else 8
        mask=(np.abs(u)-sep)**2+w*w+t*t<=6**2
        if shape=='connected':mask |= (abs(u)<8)&(w*w+t*t<=1.55**2)
    truth=mask.astype('uint16')
    if shape in ('touching','connected'):truth+=((u>0)&mask).astype('uint16')
    dist=nd.distance_transform_edt(~mask,sampling=sp)
    wall=(dist>0)&(dist<=1.45)
    image=nd.gaussian_filter((mask if condition=='filled' else wall).astype('f'),[.39/s for s in sp])
    level=4700 if condition=='contrast' else 21000
    image=image*level+950
    if condition=='illumination':image=image*(1+.55*x/20)+3000*(y/20+1)
    if condition=='reverse':image=30000-image
    rng=np.random.default_rng(seed)
    if condition=='poisson':image=rng.poisson(image/25)*25.0
    image+=rng.normal(0,1250 if condition=='gaussian' else 230,size)
    return np.clip(np.rint(image),0,65535).astype('uint16'),truth,sp

def corrupt(a,peak,rate,seed):
    rng=np.random.default_rng(seed)
    b=a.copy()
    idx=rng.permutation(a.size)[:round(a.size*rate)]
    b.flat[idx[::2]]=0
    b.flat[idx[1::2]]=peak
    return b

def synth(method,d):
    pieces=[]
    for dim in [2,3]:
        for shape in shapes:
            where=d/'trials'/f'{dim}D_{shape}.csv'
            if not where.exists():
                rows=[]
                for condition in (transforms if dim==2 else ['base']):
                    a,truth,sp=phantom(shape,condition,dim==3)
                    sigma=profile(next(t for t in catalog().itertuples() if t.key=='C2_AF555'))[0]
                    trials=[(0,42,'Raw')]
                    if condition=='base' and shape=='connected' and dim==2:
                        trials += [(r,seed,kind) for r in cfg['noise_rates'] for seed in cfg['seeds'] for kind in ['Raw','Median','Bilateral']]
                    for rate,seed,kind in trials:
                        im=corrupt(a,65535,rate,seed) if rate else a
                        sig,k,sc,med=profile(next(t for t in catalog().itertuples() if t.key=='C2_AF555'))
                        im=pre(im,kind,65535,k,sc,med,sig/sp[-1])
                        result=detect(im,sp,sigma,method,condition in ['reverse','filled'])
                        rows.append(dict(method=method,dim=dim,shape=shape,condition=condition,rate=rate,seed=seed,
                            preprocessing=kind,hash_input=hashlib.sha256(im.tobytes()).hexdigest(),
                            hash_truth=hashlib.sha256(truth.tobytes()).hexdigest(),**validate(result,truth,sp)))
                        if rate==0 and condition=='base':
                            compressed(where.with_suffix('.npz'),labels=result['labels'],region=result['region'])
                write(pd.DataFrame(rows),where)
            pieces.append(pd.read_csv(where))
    df=pd.concat(pieces,ignore_index=True)
    assert len(df)==102
    write(df,d/'synthetic.csv')
    return df

def stability(method,d):
    chunks=[]
    for m in catalog().itertuples():
        path=d/'stress'/(m.key+'.csv')
        if not path.exists():
            a,sp,loc=inputs(m,small=True)
            sig,k,sc,med=profile(m)
            rows=[]
            for kind in ['Raw','Bilateral','Median']:
                base=detect(pre(a,kind,m.peak,k,sc,med,sig/m.dx),sp,sig,method)
                for seed in cfg['seeds']:
                    for rate in cfg['noise_rates']:
                        noisy=corrupt(a,m.peak,rate,seed)
                        b=pre(noisy,kind,m.peak,k,sc,med,sig/m.dx)
                        r=detect(b,sp,sig,method)
                        rows.append(dict(method=method,**loc,seed=seed,rate=rate,preprocessing=kind,
                            noise_hash=hashlib.sha256(noisy.tobytes()).hexdigest(),
                            edge_dice=scores(r['edge'],base['edge'])['dice'],
                            wall_dice=scores(r['wall'],base['wall'])['dice'],
                            region_dice=scores(r['region'],base['region'])['dice'],
                            clean_pixels=base['region'].sum(),noisy_pixels=r['region'].sum()))
            write(pd.DataFrame(rows),path)
        chunks.append(pd.read_csv(path))
    df=pd.concat(chunks,ignore_index=True)
    assert len(df)==180
    write(df,d/'stability.csv')
    return df

def pilot(method):
    d=begin(method)
    print('Checkpoint',d,flush=True)
    s=synth(method,d)
    print('Synthetic',s.query("condition=='base' and rate==0").groupby('dim')[['dice','instance_f1']].mean(),flush=True)
    r=real(method,d)
    st=stability(method,d)
    return d,r,s,st

if __name__=='__main__':
    for m in sys.argv[1:] or methods:pilot(m)

