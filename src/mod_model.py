"""One fixed correction. Detection never accesses a clean reference."""
from mod_trace import *
from scipy import ndimage as ndi
def freeze():
    lock()
    rule=dict(sha=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),gates=G,extra='apply the same full-plane stability bounds at 5 and 10 percent; no bulk runs')
    f=M/'freeze.json'
    if not f.exists():f.write_text(json.dumps(rule,indent=2))
    assert json.loads(f.read_text())==rule
def guard(a,m,scale=1):
    b=denoise(a,m,'auto',scale)
    # A saturated plateau or wall has a spatially supported shoulder.
    # A sparse cluster of rail impulses often lacks any non-rail shoulder.
    valid=(a>0)&(a<m.peak)
    hit=(b==m.peak)&(a==m.peak)
    if not hit.any():return b
    _,s,_=sampling(m,scale)
    w=2*max(1,round(2*s))+1
    near=cv2.dilate(np.where(valid,a,0).astype('uint16'),np.ones((w,w),'B'))
    # Only repair clusters when isolated rail shocks are abundant relative to
    # a one-per-thousand contamination floor. Clean protection is unchanged.
    if np.mean((a==m.peak)&(b!=a))<.001:return b
    count=cv2.boxFilter(valid.astype('f'),-1,(w,w),normalize=False)
    mask=hit&(near<m.peak/2)&(count>0)
    if mask.any():
        b=b.copy()
        acc=cv2.boxFilter(a.astype('f')*valid,-1,(w,w),normalize=False)
        b[mask]=np.rint(acc[mask]/count[mask])
    return b
def region(st,m,scale=1,mode='auto'):
    dx,s,rad=sampling(m,scale)
    a=np.stack([guard(v,m,scale) if mode=='auto' else denoise(v,m,mode,scale) for v in st])
    mid=len(a)//2;p=params[m.key];af=m.Z>1
    if af:
        w=np.exp(-.5*((np.arange(len(a))-mid)*m.dz/p['width_um'])**2)
        u=sum(v.astype('f')*float(z) for z,v in zip(w/w.sum(),a))
        v=blur(u,2*s)
        mad=robust(v,1);otsu=core.threshold_otsu(v)
    if af and mad<otsu:
        method='native';th=mad
    else:
        method='relative'
        v=smooth(a[mid],dict(p,dx=dx,sigma=s*dx))*(-1 if m.key=='C1_Bright' else 1)
        th=core.threshold_otsu(v);th+=(locked(dict(key=m.key))['Otsu']['f']-1)*abs(th)
    cc,sz,op=label(v<=th)
    return cc,op,v,method,th
def split(cc,v,dx,rad,s,variant):
    d=core_distance(cc>0,dx)
    # Peaks must persist within one half wall under a second smoothing scale.
    def maxima_at(b):
        win=2*max(1,round(rad/dx))+1
        z=blur(d,b)
        return (z==cv2.dilate(z,np.ones((win,win),'B')))&(d>=rad)
    fine=maxima_at(s);coarse=maxima_at(2*s)
    w=2*max(1,round(rad/dx))+1
    peaks=fine&(cv2.dilate(coarse.astype('B'),np.ones((w,w),'B'))>0)
    mk,n=nd.label(peaks)
    count=np.bincount(cc[peaks],minlength=int(cc.max())+1)
    multi=(count[cc]>1)&(cc>0)
    if not multi.any():return cc,mk,n
    b=watershed(-d,mk,mask=multi)
    radius=maxima(mk,d,n+1)
    parent=np.arange(n+1)
    def root0(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]];i=parent[i]
        return i
    if variant!='peaks':
        # Persistence above saddle in physical units. A deep neck survives
        # without an intensity ridge. Broad saddles survive only with a ridge.
        g=cv2.magnitude(cv2.Sobel(v,-1,1,0),cv2.Sobel(v,-1,0,1))
        high=core.threshold_otsu(g[::4,::4])
        links={}
        for h,t,j in [(b,d,g),(b.T,d.T,g.T)]:
            p,q=h[:-1],h[1:];sel=(p>0)&(q>0)&(p!=q)
            for x,y,z,r in zip(p[sel],q[sel],np.minimum(t[:-1][sel],t[1:][sel]),j[:-1][sel]):
                k=(min(x,y),max(x,y))
                if k not in links:links[k]=[0.,0,0]
                rec=links[k];rec[0]=max(rec[0],z);rec[1]+=int(r>high);rec[2]+=1
        for (x,y),(z,hits,size) in links.items():
            low=min(radius[x],radius[y])
            weak=(low-z<rad or z>=.65*low)
            if weak and hits*2<size:parent[root0(x)]=root0(y)
    lut=np.array([root0(j) for j in range(n+1)])
    out=cc.copy();out[multi]=cc.max()+lut[b[multi]]
    return out,mk,n
def eligible(l,dx,rad):
    # Recompute after each split. All unresolved regions remain in l.
    good=np.zeros(int(l.max())+1,bool)
    for i,sl in enumerate(nd.find_objects(l),1):
        if sl is None:continue
        tile=l[sl]==i
        good[i]=core_distance(np.pad(tile,1),dx).max()>=rad
    t,loops=morphology(l*good[l],dx)
    if len(t):
        valid=np.isfinite(t[['a','b','area','perimeter','radial_rms','x_um','y_um']]).all(axis=1)&(t.px>1)&(t.a>=t.b)&(t.b>0)
        if not valid.all():
            good[t.id[~valid]]=False
            t,loops=morphology(l*good[l],dx)
    return l*good[l],t,loops
def run0(st,m,scale=1,variant='final',mode='auto'):
    dx,s,rad=sampling(m,scale)
    cc,op,v,method,th=region(st,m,scale,mode)
    d=core_distance(cc>0,dx);sz=np.bincount(cc.ravel())
    valid=maxima(cc,d,len(sz))>=rad;valid[0]=False
    if variant=='filter':
        l,_,_,cores,_=resolve(cc,dx,rad);mk,n=nd.label(cores)
    else:l,mk,n=split(cc,v,dx,rad,s,variant)
    selected,t,loops=eligible(l,dx,rad)
    state=np.zeros(l.shape,'B');state[op]=3;state[cc>0]=2;state[selected>0]=1
    assert np.array_equal(cc>0,l>0) and not (op&(selected>0)).any()
    assert not len(t) or t.px.min()>1
    return dict(region=cc,markers=mk,instances=l,measured=selected,state=state,objects=t,loops=loops,pathway=method,threshold=th,parents=int(valid.sum()),supported=int(sz[valid].sum()),seeds=n)
if __name__=='__main__':freeze()
