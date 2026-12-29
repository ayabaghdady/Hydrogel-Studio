"""Adaptive classical detector. No injected rate or image identity is used for filtering."""
from final_diagnose import *
from skimage.segmentation import watershed
def clean(a,m,mode,scale=1):
    if mode=='raw':return a
    med=cv2.medianBlur(a,3)
    if mode=='median':return med
    p=params[m.key]
    # Replace isolated rail values, protecting saturated plateaus.
    rail=(a==0)|(a==m.peak)
    bad=rail&(np.abs(a.astype('f')-med)>3*p['noise'])
    if not bad.any():return a
    # For dense corruption use non-rail neighbours in a wall-scale window
    if bad.mean()>.04:
        valid=(~rail).astype('f')
        r=max(1,round(scale*p['sigma']/m.dx))
        for w in [2*r+1,4*r+1]:
            count=cv2.boxFilter(valid,-1,(w,w),normalize=False)
            need=rail&(count>0)&((med==0)|(med==m.peak))
            if need.any():
                avg=cv2.boxFilter(a*valid,-1,(w,w),normalize=False)
                med[need]=np.rint(avg[need]/count[need]).astype(a.dtype)
                bad|=need
    return np.where(bad,med,a)
def divide(cc,dist,grad,u,cut,s):
    if not cc.any():return cc
    # Peaks within a half wall width compete. Plateaus get one marker.
    w=2*max(1,round(3*s))+1
    peaks=(dist>0)&(dist==cv2.dilate(dist,np.ones((w,w),'B')))
    mk,n=nd.label(peaks,np.ones((3,3)))
    present=np.bincount(cc[peaks],minlength=int(cc.max())+1)
    multi=present[cc]>1
    if not multi.any():return cc
    ridge=np.clip(grad/(np.percentile(grad[::4,::4],90)+1e-8),0,1)
    height=-dist+s*.5*(ridge+(u>np.median(u[cc>0])).astype('f'))
    bas=watershed(height,mk,mask=multi)
    radius=np.zeros(n+1);np.maximum.at(radius,mk[peaks],dist[peaks])
    # Suppress artificial splits when two basins meet at a broad saddle.
    parent=np.arange(n+1)
    def find(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]];i=parent[i]
        return i
    for b,d in [(bas,dist),(bas.T,dist.T)]:
        a,c=b[:-1],b[1:]
        sel=(a!=c)&(a>0)&(c>0)
        x,y=a[sel],c[sel]
        merge=np.minimum(d[:-1][sel],d[1:][sel])>=.65*np.minimum(radius[x],radius[y])
        for i,j in zip(x[merge],y[merge]):parent[find(i)]=find(j)
    lut=np.array([find(i) for i in range(n+1)])
    out=cc.copy();out[multi]=cc.max()+lut[bas[multi]]
    return out
def detect(st,m,mode='auto',stage=3,scale=1.,mid=None):
    if mid is None:mid=len(st)//2
    p=dict(params[m.key]);p['dx']=m.dx/scale;s=p['sigma']/p['dx']
    raw=st[mid];a=clean(raw,m,mode,scale)
    sign=-1 if m.key=='C1_Bright' else 1
    u=sign*smooth(a,p)
    th=core.threshold_otsu(u);cut=th+(locked(dict(key=m.key))['Otsu']['f']-1)*abs(th)
    cc,sz,op=label(u<=cut)
    dist=cv2.distanceTransform((cc>0).astype('B'),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)
    gx=cv2.Sobel(u,cv2.CV_32F,1,0);gy=cv2.Sobel(u,cv2.CV_32F,0,1)
    grad=cv2.magnitude(gx,gy)
    l=divide(cc,dist,grad if stage>=2 else grad*0,u,cut,s) if stage else cc
    n=int(l.max())+1
    ids=np.flatnonzero(np.bincount(l.ravel())[1:])+1
    def avg(v,mask):
        ix=l[mask]
        return np.bincount(ix,weights=v[mask],minlength=n)/np.maximum(1,np.bincount(ix,minlength=n))
    def maxval(v):
        arr=np.zeros(n);sel=l>0
        np.maximum.at(arr,l[sel],v[sel]);return arr
    radius=maxval(dist)
    rim=core.surface(l>0)
    w=2*max(1,round(2*s))+1
    se=np.ones((w,w),'B')
    sample=grad[::4,::4]
    high=core.threshold_otsu(sample)
    sob=grad>high
    edge=cv2.Canny(np.uint8(np.clip((u-u.min())*255/max(1e-7,float(np.ptp(u))),0,255)),high*100/max(1e-7,float(np.ptp(u))),high*255/max(1e-7,float(np.ptp(u))),L2gradient=True)
    evidence=avg(cv2.dilate((sob|(edge>0)).astype('B'),se),rim)
    contrast=avg(cv2.dilate(u,se),rim)-avg(u,l>0)
    axial=np.zeros(n)
    for j in range(len(st)):
        if j==mid:continue
        z=clean(st[j],m,mode,scale).astype('f')
        v=blur(z,s)
        zsup=avg(cv2.dilate(v,se),rim)-avg(v,l>0)
        axial=np.maximum(axial,np.clip(zsup/p['noise'],0,1)*np.exp(-.5*(m.dz/p['width_um'])**2))
    # Resolution test on inscribed distance, not total area. Weak walls can
    # qualify via interior contrast and adjacent-plane evidence.
    score=evidence+axial+np.clip(contrast/(np.std(u)+1e-7),0,1)
    keep=radius>=s
    if stage>=2:keep&=(evidence>.1)|(contrast>np.std(u)*.5)
    if stage>=3:keep&=(score>=.5)
    keep[0]=False
    ev=pd.DataFrame({k:v[ids] for k,v in dict(radius_um=radius*p['dx'],edge=evidence,contrast=contrast,axial=axial,score=score,keep=keep).items()})
    ev['id']=ids
    return dict(labels=l,body=keep[l],opened=op,ev=ev,cut=float(cut),n=int(keep.sum()),changed=float((a!=raw).mean()))
def prediction(st,m,mode='auto',stage=3,scale=1,mid=None):
    d=detect(st,m,mode,stage,scale,mid)
    return d['labels']*d['body']
