"""Calibrated multiscale native-count hypotheses. No geometric repair."""
from phys_history import R
from auto_methods import *
cv2.setNumThreads(1)
def stack(m,z,n=1):
    return np.stack([v.read_one(m,h) for h in range(max(0,z-n),min(m.Z,z+n+1))])
def blur(a,s):
    return cv2.GaussianBlur(a,(0,0),float(s),borderType=cv2.BORDER_REFLECT)
def cut(u,f):
    med=np.median(u)
    return float(med+3*f*1.4826*np.median(np.abs(u-med)))
def label(b):
    n,l,stats,_=cv2.connectedComponentsWithStats(b.view('uint8'),connectivity=4)
    sizes=stats[:,4].copy();sizes[0]=0
    edge=np.zeros(n,bool);edge[core.frame_ids(l,[0,1])]=True;edge[0]=False
    op=edge[l];l[op]=0;sizes[edge]=0
    return l,sizes,op
def match(l,sz,r,rs):
    # Strict majority on both sides precludes ambiguous splits and merges.
    sel=(l>0)&(r>0)
    out=np.zeros(len(sz))
    if sel.any():
        code,num=np.unique(l[sel].astype('int64')*len(rs)+r[sel],return_counts=True)
        a,b=np.divmod(code,len(rs))
        np.maximum.at(out,a,num/np.maximum(sz[a],rs[b]))
    return out
def frac(l,condition):
    n=np.bincount(l.ravel())
    return np.bincount(l[condition],minlength=len(n))/np.maximum(1,n)
def signal(st,m,scale=1.,f=1.,zindex=None):
    if zindex is None:zindex=len(st)//2
    p=params[m.key];s=p['sigma']*scale/m.dx
    active=m.Z>1
    # In-plane C1 field correction, signed according to the reviewed polarity.
    if active:
        w=np.exp(-.5*((np.arange(len(st))-zindex)*m.dz/p['width_um'])**2)
        u=sum(a.astype('f')*float(v) for a,v in zip(st,w/w.sum()))
    else:
        u=st[zindex].astype('f')
        bg=blur(u,24*s)
        u=np.arcsinh((u-bg)/(np.abs(bg)+3*p['noise']))*(-1 if m.key=='C1_Bright' else 1)
    def one(a,sigma):
        v=blur(a,sigma)
        threshold=cut(v,f) if active else core.threshold_otsu(v)
        if not active:threshold+=(f-1)*abs(threshold)
        return v,threshold,v<=threshold
    v,th,net=one(u,2*s if active else s)
    l,sz,op=label(net)
    obs=[]
    for mult in ([1.5,2.5] if active else [.75,1.25]):
        z,ss,_=label(one(u,s*mult)[2])
        obs.append(match(l,sz,z,ss))
    axial=[]
    for j in range(len(st)):
        if j==zindex:continue
        z,ss,_=label(one(st[j].astype('f'),2*s)[2])
        axial.append(match(l,sz,z,ss))
    peak=np.max(axial,axis=0) if axial else np.ones(len(sz))
    # Rim support at the native central plane. Compare counts outside each
    # component against the central-plane cut, independent of the pooled mask.
    central=st[zindex].astype('f') if active else u
    central=blur(central,2*s if active else s)
    limit=cut(central,f) if active else th
    central=nd.maximum_filter(central,size=2*max(1,round(s))+1)
    yy,xx=np.where(core.surface(l>0));ix=l[yy,xx]
    hits=np.zeros(len(sz));total=hits.copy()
    for dy,dx in [(0,1),(0,-1),(1,0),(-1,0)]:
        side=l[yy+dy,xx+dx]==0
        total+=np.bincount(ix[side],minlength=len(sz))
        hits+=np.bincount(ix[side&(central[yy+dy,xx+dx]>limit)],minlength=len(sz))
    confidence=hits/np.maximum(total,1)
    stable=(sz>0)&(np.minimum(*obs)>.5)&(peak>.5)&(confidence>.5)
    body=stable[l]
    ev=pd.DataFrame(dict(id=np.flatnonzero(sz),pixels=sz[sz>0],fine=obs[0][sz>0],coarse=obs[1][sz>0],rim=confidence[sz>0],axial=peak[sz>0] if axial else np.nan,stable=stable[sz>0]))
    return dict(body=body,labels=l,opened=op,wall=~net,ev=ev,cut=th,n=int(stable.sum()),area=float(body.mean()))
def dev():
    for t in fields:
        m=cat[t['key']];a=stack(m,t['z']);d=signal(a,m)
        print(m.key,d['n'],len(d['ev']),d['area'],d['ev'].nlargest(2,'pixels').round(3).to_dict('records'),flush=True)
        d['ev'].to_csv(R/(m.key+'_pilot2.csv'),index=False)
if __name__=='__main__':dev()
