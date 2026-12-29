"""Shared analysis service. All spatial arrays in YX or ZYX order."""
import sys,time,json,logging,hashlib
from pathlib import Path
from functools import lru_cache
import numpy as np,pandas as pd,cv2
from scipy import ndimage as nd
from skimage.segmentation import find_boundaries
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
OUT=ROOT/'results/studio'
METHODS=['Studio','Modular','Sobel','Canny','Otsu','Watershed','Physical02','ML candidate','Recovery','ML recovery','Local evidence','Map evidence']
RESEARCH={'Random Forest':'RF','RF hybrid':'Hybrid','Patch CNN':'Conv','Patch CNN + watershed':'ConvWS'}
METHODS.extend(RESEARCH)

def research(arr,m,method):
    """Same frozen inference as the comparative run. No reference or noise rate."""
    name=RESEARCH[method]
    if name in ('RF','Hybrid'):
        from auto_methods import prepare,segment
        from final_hold import locked
        pre=prepare(arr,m,[name])
        w=locked(dict(key=m.key))[name]
        result=segment(pre,name,w['f'],m,1,w['neck'])
        result['probability']=pre[name]
        return result
    import os
    keys=('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS')
    saved={k:os.environ.get(k) for k in keys}
    threads=cv2.getNumThreads()
    try:
        from studio.def_net import neural
    finally:
        cv2.setNumThreads(threads)
        for key,value in saved.items():
            if value is None:os.environ.pop(key,None)
            else:os.environ[key]=value
    return dict(neural(arr,m,name=='ConvWS'))[name]
def catalog():
    return pd.read_csv(ROOT/'results/phase1_v3/exploration/acquisition.csv').set_index('key').to_dict('index')
def tables():
    names=['modular_audit/'+k for k in ('gates','synthetic','native','transforms','shapes')]+['detection_audit/'+k for k in ('clean','stability','sparse','critical','noise')]+['phase1_v3/exploration/acquisition']
    paths=[ROOT/'results'/(n+'.csv') for n in names]+list(OUT.glob('*/*.csv'))
    return {f'{p.parent.name} / {p.stem}':p for p in paths if p.is_file()}
@lru_cache(maxsize=3)
def read(key,z):
    import mod_native as b
    a=b.v.read_one(b.cat[key],z)
    a.setflags(write=False)
    return a
def psnr(a,b,peak):
    mse=np.mean((a.astype('f')-b)**2,dtype='d')
    return float(10*np.log10(peak**2/mse)) if mse else float('inf')
def pre(a,m,name,n):
    import mod_native as b
    if name=='none':return a
    if name=='blind':return b.guard(a if a.flags.writeable else a.copy(),m)
    if name=='median':return nd.median_filter(a,n) if n>5 else cv2.medianBlur(a,n)
    if name=='average':return cv2.blur(a,(n,n))
    if name=='gaussian':return cv2.GaussianBlur(a,(n,n),0)
    if name=='bilateral':
        x=a.astype('f')/m.peak
        return np.rint(cv2.bilateralFilter(x,n,max(1/m.peak,float(x.std()/2)),n/3)*m.peak).astype('uint16')
    if name=='clahe':
        u=cv2.createCLAHE(2,(n,n)).apply(np.rint(a.astype('f')*65535/m.peak).astype('uint16'))
        return np.rint(u.astype('f')*m.peak/65535).astype('uint16')
    raise ValueError(name)
def analyze(a,m,method,filtering,size,volume):
    import mod_native as b
    if volume:
        from studio.volume import run
        if method!='Studio' or m.Z==1 or filtering not in ('blind','median','none','gaussian','shield'):
            raise ValueError('Volume requires AF555, Studio and blind, median, none or gaussian filtering')
        if filtering=='shield':
            from studio.slabs import analyze as slab
            d=slab(a,(m.dz,m.dy,m.dx),m.peak)
        else:d=run(a,(m.dz,m.dy,m.dx),m.peak,filtering)
        l=d['labels']
        state=np.select([l>0,d['open'],d['unresolved']],[1,3,2],0).astype('B')
        reg=nd.label((state==1)|(state==2))[0]
        return dict(networks=d["networks"] if "networks" in d else nd.label(d["open"])[0],region=reg,instances=l,measured=l,state=state,markers=d['markers'],processed=d['processed'],summary=d['summary'],table=d['table'],boundary=find_boundaries(l),probability=None)
    arr=np.stack([pre(x,m,filtering,size) for x in a])
    center=arr[len(arr)//2]
    if method in ('Studio','ML candidate','Modular','Recovery','ML recovery','Local evidence','Map evidence'):
        if method in ('Local evidence','Map evidence'):
            from studio.final_engine import correction
            d=correction(arr,m,b.run0(arr,m,mode='raw'),method=='Map evidence')
        elif method in ('Recovery','ML recovery'):
            from studio.recovery import recover
            d=recover(arr,m)[int(method=='ML recovery')]
        elif method=='Modular':d=b.run0(arr,m,mode='raw')
        else:
            from studio.science import detect2d
            d=detect2d(arr,m,'raw',method=='ML candidate')
        t=d['objects']
        r={k:d[k] for k in ('region','measured','instances','markers','state')}
        r.update({k:d[k] for k in ('added','declined','rim_score') if k in d})
        if 'added' in d:r['summary_added']=int(d['added'].sum())
        r.update(probability=d.get('probability'),boundary=find_boundaries(d['instances']),summary=dict(route=d['pathway'],threshold=d['threshold']),**d['loops'])
    else:
        d=research(arr,m,method) if method in RESEARCH else b.baseline(arr,m) if method=='Physical02' else b.classical0(arr,m,method)
        l=d['labels'];keep,t,loops=b.eligible(l*d['body'],m.dx,b.sampling(m)[2])
        r=dict(instances=l,measured=keep,markers=np.zeros_like(l),state=np.select([keep>0,l>0,d['opened']],[1,2,3],0).astype('B'),region=nd.label(l>0)[0],boundary=d['wall'] if method in ('Sobel','Canny') else find_boundaries(l),probability=None,summary=dict(markers='unavailable'),**loops)
        if method in RESEARCH:
            r['probability']=d['probability']
            r['summary']['route']=RESEARCH[method]+' experimental'
            if 'markers' in d:
                r['markers']=d['markers']
                r['summary']['markers']=int(d['markers'].max())
    if len(t):t['eccentricity']=np.sqrt(np.maximum(0,1-(t.b/t.a)**2))
    r['summary'].update(count=len(t),density_mm2=len(t)*1e6/(center.size*m.dx*m.dy),occupancy=float((r['measured']>0).mean()),area_um2=float((r['measured']>0).sum()*m.dx*m.dy))
    return dict(**r,table=t,processed=center)

def run(key,z,method='Studio',volume=False,noise=0,seed=42,filtering='blind',size=3,cancel=lambda:False,progress=lambda i:None):
    import mod_native as b
    start=time.monotonic()
    def step(n):
        if cancel():raise InterruptedError('Analysis cancelled')
        progress(n)
    step(1)
    m=b.cat[key]
    if method not in METHODS or not 0<=z<m.Z or not 0<=noise<=100 or size not in range(1,32,2):raise ValueError('Invalid setting')
    if volume and m.Z<2:raise ValueError('Config 1 has no Z stack')
    n=12 if volume else int(m.Z>1)
    x,y=(max(0,m.X//2-192),max(0,m.Y//2-192)) if volume else (0,0)
    frames=[]
    for j in range(-n,n+1):
        if volume and not 0<=z+j<m.Z:continue
        plane=read(key,min(m.Z-1,max(0,z+j)))
        frames.append(plane[y:y+384,x:x+384].copy() if volume else plane)
        step(3+int(25*len(frames)/(2*n+1)))
    clean=np.stack(frames)
    noisy=b.noisy(clean,m,noise,seed) if noise else clean
    step(31)
    r=analyze(noisy,m,method,filtering,size,volume)
    step(63)
    ref=analyze(clean,m,method,filtering,size,volume) if noise else r
    step(89)
    raw,perturbed=(clean,noisy) if volume else (clean[n],noisy[n])
    meta=dict(key=key,z=z,method=method,volume=volume,noise=noise,seed=seed,filtering=filtering,size=size,x0=x,y0=y,z0=max(0,z-n) if volume else z,dx=m.dx,dy=m.dy,dz=m.dz,peak=m.peak,source=str(m.source),status='Experimental / biological accuracy unknown')
    sm=r['summary']
    sm.update(input_psnr=psnr(raw,perturbed,m.peak),filtered_psnr=psnr(raw,r['processed'],m.peak),regions=int(np.unique(r['region'][r['region']>0]).size),instances=int(np.unique(r['instances'][r['instances']>0]).size))
    sm.update({'stability_'+k:v for k,v in b.metric(ref['measured'],r['measured'],m.dx).items() if k in ['iou','f1','err_count','err_occupancy','split','merge']})
    for k in ('area_um2','total_void_um3','porosity'):
        if k in sm:
            a=ref['summary'][k];sm['error_'+k]=abs(sm[k]-a)/a if a else np.nan
    sm['runtime_s']=round(time.monotonic()-start,3)
    r.update(raw=raw,noisy=perturbed,meta=meta,reference=ref['measured'])
    step(100)
    logging.info('%s %s',meta,sm)
    return r
def serial(obj):
    if isinstance(obj,dict):return {k:serial(v) for k,v in obj.items()}
    if isinstance(obj,np.generic):return serial(obj.item())
    if isinstance(obj,float) and not np.isfinite(obj):return 'Infinity' if obj>0 else None
    return obj

def export(result,folder):
    """Create a unique run folder. Coordinates of volumes are ROI-local in microns."""
    from matplotlib.figure import Figure
    from skimage.measure import marching_cubes
    from PIL import Image
    r=result;m=r['meta']
    path=Path(folder)/(m['key']+'_Z'+str(m['z'])+'_'+str(time.time_ns()))
    path.mkdir(parents=True)
    t=r['table']
    t.to_csv(path/'measurements.csv',index=False)
    np.savez_compressed(path/'layers.npz',**{k:v for k,v in r.items() if isinstance(v,np.ndarray)})
    version={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/'studio').glob('*.py')}
    rec=serial(dict(meta=m,summary=r['summary'],sha256=version,units='ROI-local um, um2, um3, degrees. density per mm2. fractions 0-1. PSNR dB'))
    (path/'run.json').write_text(json.dumps(rec,indent=2))
    def plane(a):return a[m['z']-m['z0']] if a.ndim==3 else a
    a=plane(r['raw'])
    lo,hi=np.percentile(a,[.5,99.5])
    im=np.repeat((np.clip((a.astype(float)-lo)/max(1,hi-lo),0,1)*255).astype('B')[...,None],3,2)
    im[plane(r['boundary'])]=[36,181,165]
    im[find_boundaries(plane(r['measured']))]=[255,195,86]
    Image.fromarray(im).save(path/'overlay.png')
    if m['volume'] and np.any(r['measured']):
        sp=np.array([m['dz'],m['dy'],m['dx']])
        vert,faces,*_=marching_cubes(np.pad((r['measured']>0).astype('B'),1),.5,spacing=sp)
        with (path/'measured.obj').open('w') as f:
            np.savetxt(f,(vert-sp)[:,::-1],fmt='v %.6f %.6f %.6f')
            np.savetxt(f,faces[:,::-1]+1,fmt='f %d %d %d')
    fig=Figure(figsize=(8,3),layout='constrained')
    ax,bx=fig.subplots(1,2)
    ax.hist(a.ravel(),128,color='#218878');ax.set(xlabel='Native counts',ylabel='Pixels')
    k='volume_um3' if m['volume'] else 'area'
    if len(t):bx.hist(t[k],bins='auto',color='#476289')
    bx.set(xlabel='Volume (um3)' if m['volume'] else 'Area (um2)',ylabel='Eligible candidates')
    fig.savefig(path/'distribution.png')
    (path/'report.html').write_text('<meta charset=utf-8><title>Hydrogel analysis</title><h1>Experimental results</h1><p>Amber marks measurable contours. Teal shows boundary evidence. Biological accuracy unknown.</p><img width="720" src="overlay.png"><br><img src="distribution.png"><pre>'+json.dumps(rec,indent=2)+'</pre>'+t.to_html(index=False))
    return path
