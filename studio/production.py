"""Resumable native research outputs. STOP file cancels at plane boundaries."""
from studio.final_engine import *
from studio.backend import read as native
from concurrent.futures import ThreadPoolExecutor
def save(p,**d):
    with open(str(p)+'.part','wb') as f:np.savez(f,**d)
    os.replace(str(p)+'.part',p)
def rawfile(p,a):
    with open(str(p)+'.part','wb') as f:np.save(f,a)
    os.replace(str(p)+'.part',p)
def paths(k):
    p=D/k;p.mkdir(exist_ok=True)
    return p
def native_stage(job):
    k,z=job;m=cat[k];p=paths(k);dst=p/f'in{z}.npz'
    if dst.exists():return
    check()
    raw=native(k,z);b=filtered_plane(raw,m)
    save(dst,raw=raw,clean=b)
    if z%40==0:print(k,z,flush=True)
def main(mode):
    jobs=[(k,z) for k,m in cat.items() for z in range(m.Z)]
    start=time.monotonic()
    if mode=='read':
        with ThreadPoolExecutor(2) as pool:list(pool.map(native_stage,jobs))
    elif mode=='planes':
        with ThreadPoolExecutor(2) as pool:list(pool.map(section,jobs))
    elif mode=='volume':
        for k,m in cat.items():
            if m.Z>1:volume(k,m)
    print(mode,'done',time.monotonic()-start,psutil.Process().memory_info().peak_wset/2**20)

@lru_cache(maxsize=10)
def clean_slice(k,z):
    with np.load(paths(k)/f'in{z}.npz') as f:return f['clean']
def section(job):
    k,z=job;m=cat[k];p=paths(k);f=p/f'section{z}.npz'
    if f.exists():return
    check()
    start=time.monotonic()
    st=np.stack([clean_slice(k,int(np.clip(z+j,0,m.Z-1))) for j in ([-1,0,1] if m.Z>1 else [0])])
    d=run0(st,m,mode='raw')
    l=d['instances'];b=d['measured'];v=d['state'];t=d['objects']
    assert np.array_equal(v==1,b>0) and np.array_equal(l>0,d['region']>0)
    if len(t):t['eccentricity']=np.sqrt((1-(t.b/t.a)**2).clip(0,1))
    else:t=pd.DataFrame(columns=['id','area','x_um','y_um','a','b'])
    t.to_csv(p/f'objects{z}.csv',index=False)
    n,op,stats,_=local_cc(v==3)
    faces=np.zeros(n,'B')
    for edge in (op[0],op[-1],op[:,0],op[:,-1]):faces[np.unique(edge)]+=1
    faces[0]=0
    with np.load(p/f'in{z}.npz') as data:a=data['raw']
    lo,hi=np.percentile(a[::4,::4],[1,99.7])
    im=cv2.cvtColor((np.clip((a.astype('f')-lo)/max(1,hi-lo),0,1)*255).astype('B'),cv2.COLOR_GRAY2BGR)
    im[find_boundaries(l)]=(50,174,255);im[find_boundaries(b)]=(162,243,22)
    for h in t.itertuples():
        cv2.ellipse(im,(round(h.x_px),round(h.y_px)),(round(h.a/m.dx),round(h.b/m.dy)),h.angle_deg if np.isfinite(h.angle_deg) else 0,0,360,(237,117,185),1)
    assert cv2.imwrite(str(p/f'overlay{z}.jpg'),im,[cv2.IMWRITE_JPEG_QUALITY,90])
    rec=dict(key=k,z=z,route=d['pathway'],threshold=float(d['threshold']),regions=int(len(np.unique(d['region']))-1),instances=int(len(np.unique(l))-1),eligible=len(t),partial=int((faces==1).sum()),channels=int((faces>=2).sum()),density_mm2=len(t)*1e6/(a.size*m.dx*m.dy),occupancy=float((b>0).mean()),unresolved_fraction=float((v==2).mean()),flag='provisional' if len(t) else 'empty',seconds=time.monotonic()-start)
    (p/f'section{z}.json').write_text(json.dumps(rec))
    # Lossless PNG label fields when IDs fit. Fall back to packed bytes otherwise.
    layers={}
    for name,q in [('state',v),('instances',l),('region',d['region']),('open',op)]:
        if q.max()<=65535:layers[name]=cv2.imencode('.png',q.astype('uint16' if q.max()>255 else 'uint8'),[cv2.IMWRITE_PNG_COMPRESSION,1])[1]
        else:layers[name]=cv2.imencode('.png',np.ascontiguousarray(q.astype('<i4')).view('B').reshape(*q.shape,4))[1]
    save(f,**layers,faces=faces,**d['loops'])
    if z%20==0:print(k,z,len(t),rec['seconds'],flush=True)
def unpack(f,key):
    a=cv2.imdecode(f[key],-1)
    return a.view('<i4').squeeze(-1) if a.ndim==3 else a
if __name__=='__main__':main(sys.argv[1])
