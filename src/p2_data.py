"""Bounded acquisition, checkpoint and experimental data management."""
from p2_core import *
import phase1_v3 as v
import hashlib, os, sys, time, io, platform
import pandas as pd
import scipy, skimage
from functools import lru_cache

D=root/'results'/'phase2_v3'
P=v.OUT/'preprocessing'
def csv(path):return pd.read_csv(path,converters={c:float for c in ('sigma1_um','noise_scale_dn')})
params=csv(P/'tiles.csv')
phase1=pd.read_csv(P/'filters.csv')
@lru_cache
def catalog():
    cat=v.catalog()
    ref=pd.read_csv(v.OUT/'exploration/acquisition.csv')
    assert list(cat.xml_sha256)==list(ref.xml_sha256)
    return cat

def profile(m):
    t=params[(params.key==m.key)&(params.z==m.Z//2)].iloc[0]
    g=phase1[(phase1.key==m.key)&(phase1.z==m.Z//2)]
    diam=lambda method:int(g[g.method==method].kernel_or_grid.iloc[0])
    return float(t.sigma1_um),diam('Bilateral 1'),2*float(t.noise_scale_dn),diam('Median 1')

def pre(a,kind,peak,k,sc,med,space):
    if kind=='Raw':return a
    if kind=='Median':return nd.median_filter(a,size=(med,med),mode='reflect')
    def one(im):
        return cv2.bilateralFilter(im.astype('f')/peak,k,sc/peak,
                    space, borderType=cv2.BORDER_REFLECT)*peak
    return one(a) if a.ndim==2 else np.stack([one(b) for b in a])

def inputs(m,volume=False,small=False):
    key=m.key; z=m.Z//2
    size=cfg['noise_width'] if small else (cfg['volume_width'] if volume else cfg['context'])
    cx,cy=cfg['centers'][key]
    if small:
        t=params[(params.key==key)&(params.z==z)].iloc[0]
        cx,cy=int(t.x+t.w//2),int(t.y+t.h//2)
        # Native, wall-rich tile for stability, selected independently of the detectors.
        im=v.read_one(m,z)
        top=im.reshape(m.Y//8,8,m.X//8,8).mean((1,3))
        y0,x0=int(t.y)//8,int(t.x)//8
        sub=top[y0:y0+64,x0:x0+64]
        yy,xx=np.unravel_index(nd.uniform_filter(sub,16).argmax(),sub.shape)
        cx,cy=(x0+xx)*8,(y0+yy)*8
    y=max(0,min(cy-size//2,m.Y-size));x=max(0,min(cx-size//2,m.X-size))
    half=cfg['volume_planes']//2 if volume else 0
    assert not volume or m.Z>1
    with v.czifile.CziFile(str(root/m.source)) as c:
        a=np.stack([v.read(c,m,j)[y:y+size,x:x+size].copy() for j in range(z-half,z+half+1)]).squeeze()
    sp=(m.dz,m.dy,m.dx) if volume else (m.dy,m.dx)
    return a,sp,dict(key=key,x=x,y=y,z=z,first=z-half,last=z+half,width=size,
        dx=m.dx,dy=m.dy,dz=m.dz if volume else None,sha256=hashlib.sha256(a.tobytes()).hexdigest())

def compressed(p,**arrays):
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix('.tmp')
    with tmp.open('wb') as file:np.savez_compressed(file,**arrays)
    os.replace(tmp,p)

def write(frame,p):
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix('.tmp')
    frame.to_csv(tmp,index=False)
    os.replace(tmp,p)

def begin(method):
    assert method in methods
    d=D/method
    d.mkdir(exist_ok=True,parents=True)
    files=[root/'configs/phase2_v3.json',root/'configs/phase1_v3.json',P/'tiles.csv',P/'filters.csv',
        Path(v.__file__),root/'src/p2_core.py',Path(__file__),root/'src/p2_trials.py']
    env=dict(method=method,python=sys.version,versions=[np.__version__,scipy.__version__,skimage.__version__,cv2.__version__],
             files={str(f.relative_to(root)):hashlib.sha256(f.read_bytes()).hexdigest() for f in files},
             inputs={m.source:[m.xml_sha256,m.bytes,(root/m.source).stat().st_mtime_ns] for m in catalog().itertuples()})
    code=hashlib.sha256(json.dumps(env,sort_keys=True).encode()).hexdigest()[:12]
    d=d/code
    d.mkdir(exist_ok=True)
    (d/'run.json').write_text(json.dumps(env,indent=2))
    return d

def summarize(res):
    enclosed=res['labels']*res['region']
    return dict(cut=res['cut'],gradient_cut=res['gcut'],edge_pct=res['edge'].mean()*100,
        wall_pct=res['wall'].mean()*100,network_components=res['components'],
        added_pct=res['added'].mean()*100,accessible_pct=res['accessible'].mean()*100,
        closed_pct=res['region'].mean()*100,partial_pct=res['partial'].mean()*100,
        ambiguous_pct=res['uncertain'].mean()*100,instances=np.unique(enclosed[enclosed>0]).size,
        partial_instances=np.unique(res['labels'][res['partial']]).size,seeds=res['seeds'])

def real(method,d):
    chunks=[]
    for volume in (False,True):
        for m in catalog().itertuples():
            if volume and m.Z==1:continue
            mode='3D' if volume else '2D'
            dest=d/mode/m.key
            sig,k,sc,med=profile(m)
            checkpoint=dest/'results.csv'
            if not checkpoint.exists():
                a,sp,loc=inputs(m,volume)
                rows=[]
                for name,kind,reverse in [('native','Raw',False),('bilateral','Bilateral',False),('inverse','Raw',True)]:
                    start=time.perf_counter()
                    b=pre(a,kind,m.peak,k,sc,med,sig/m.dx)
                    r=detect(b,sp,sig,method,reverse)
                    stat=summarize(r)
                    labels=r['labels']
                    compact=labels.astype('uint16' if labels.max()<65536 else 'uint32')
                    # Complement and contour are recoverable from wall and region.
                    keep={q:r[q] for q in ['edge','wall','added','accessible','region','partial','uncertain']}
                    compressed(dest/(name+'.npz'),**keep,labels=compact)
                    rows.append(dict(method=method,mode=mode,variant=name,**loc,**stat,
                        sigma_um=sig,diameter=k,color_dn=sc,seconds=time.perf_counter()-start))
                    del r,keep,compact,labels,b
                write(pd.DataFrame(rows),checkpoint)
                print(method,mode,m.key,[(r['variant'],r['instances'],r['partial_instances']) for r in rows],flush=True)
            chunks.append(pd.read_csv(checkpoint))
    frame=pd.concat(chunks,ignore_index=True)
    assert len(frame)==24
    write(frame,d/'real.csv')
    return frame

