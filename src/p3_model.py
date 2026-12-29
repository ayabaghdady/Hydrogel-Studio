"""Additional independent raw-plane edge tests. Never bridge gaps."""
from phys_protocol import *
from phys_model import signal as baseline
old=R
R=root/'results/physical03'
R.mkdir(exist_ok=True)
def evidence(l,u,s,noise,af):
    # Signed cross-boundary profiles on the original central plane
    n=int(l.max())+1
    r=max(1,round(3*s))
    v=blur(u,s)
    yy,xx=np.where(core.surface(l>0))
    k=l[yy,xx]
    gx=cv2.Sobel(v,cv2.CV_32F,1,0,scale=.125)
    gy=cv2.Sobel(v,cv2.CV_32F,0,1,scale=.125)
    # Estimate typical gradient from a regular subsample
    floor=np.median(np.hypot(gx[::4,::4],gy[::4,::4]))
    mag=np.hypot(gx[yy,xx],gy[yy,xx])
    hi=cv2.dilate(v,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*r+1,)*2))
    lo=cv2.erode(v,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*r+1,)*2))
    contrast=hi[yy,xx]-lo[yy,xx]
    def mean(a):return np.bincount(k,weights=a,minlength=n)/np.maximum(1,np.bincount(k,minlength=n))
    corepix=cv2.erode((l>0).astype('B'),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*r+1,)*2))>0
    if af:
        corepix=cv2.erode(corepix.astype('B'),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*r+1,)*2))>0
    resolved=np.bincount(l[corepix],minlength=n)>0
    # Joint majority, against native noise and observed background gradients
    inside=np.bincount(l[corepix],weights=v[corepix],minlength=n)/np.maximum(1,np.bincount(l[corepix],minlength=n))
    good=(mag>floor)&(contrast>noise)&(hi[yy,xx]>inside[k])
    return mean(good),mean(contrast),resolved,mean(mag)
def signal(st,m,scale=1.,f=1.,zindex=None):
    if zindex is None:zindex=len(st)//2
    d=baseline(st,m,scale,f,zindex)
    l=d['labels'];op=d['opened'];ev=d['ev'].copy()
    p=params[m.key];s=p['sigma']*scale/m.dx
    raw=st[zindex].astype('f')
    af=m.Z>1
    u=raw if af or m.key=='C1_DsRed' else -raw
    def qualify(l,e):
        g,c,r,h=evidence(l,u,s,p['noise'],af)
        i=e.id.to_numpy(dtype=int)
        e['edge_fraction']=g[i];e['contrast_native']=c[i];e['resolved']=r[i];e['gradient']=h[i]
        e['supported']=(g[i]>.5)&r[i]
    qualify(l,ev)
    ev['prior']=ev.stable
    ev['stable']=ev.supported & (ev.prior | ((ev.rim>.5)&(ev.fine>.5)&(ev.axial>.5 if af else ev.coarse>.5)))
    ev['route']='primary'
    # Alternate partition. Only add holes wholly within the open class.
    def alternate(a):
        if af:
            v=blur(a.astype('f'),2*s)
            return v, v<=cut(v,2*f/3)
        v=blur(u,s)
        # box statistics at four wall widths, stabilized by measured noise
        w=2*round(12*s)+1
        avg=lambda x:cv2.boxFilter(x,-1,(w,w))
        bg=avg(v)
        z=(v-bg)/np.sqrt(np.maximum(0,avg(v*v)-bg*bg)+p['noise']**2)
        return z,z<=max(0.,core.threshold_otsu(z))*f
    v,b=alternate(raw)
    a,sz,_=label(b)
    ix=np.flatnonzero(sz)
    if len(ix):
        ok=np.ones(len(sz),bool);ok[0]=False
        ok[np.unique(a[l>0 if not af else ~op])]=False
        if af:
            ax=np.maximum.reduce([match(a,sz,*label(alternate(h)[1])[:2]) for j,h in enumerate(st) if j!=zindex])
        else:ax=np.ones(len(sz))
        idx=ix[ok[ix]]
        e=pd.DataFrame(dict(id=idx,pixels=sz[idx],axial=ax[idx] if af else np.nan))
        qualify(a,e)
        e['stable']=e.supported & (ax[idx]>.5)
        e['prior']=False;e['route']='alternate'
        # Record all alternate hypotheses separately, including failures.
        offset=int(l.max())
        e['id']+=offset
        keep=np.zeros(len(sz),bool);keep[idx]=True
        if not af:
            keep[idx]=e.stable
            e=e[e.stable]
        sel=keep[a];d['wall'][sel]=False;l[sel]=a[sel]+offset;op[sel]=False
        ev=pd.concat([ev,e],ignore_index=True)
    take=np.zeros(int(l.max())+1,bool)
    take[ev.loc[ev.stable,'id'].astype(int)]=True
    body=take[l]
    d.update(body=body,ev=ev,n=int(take.sum()),area=float(body.mean()),pre=v,raw99=float(np.percentile(raw[::4,::4],99)),rawmed=float(np.median(raw[::4,::4])),alt_fraction=float(b.mean()))
    return d
