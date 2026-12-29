"""Optional studio variant. No inference-time access to reference labels."""
from mod_model import *
from functools import lru_cache

S=root/'results/studio/science'

def filtered(st,m,mode):
    if mode not in ('raw','auto','median'):raise ValueError(mode)
    return np.stack([guard(v,m) if mode=='auto' else denoise(v,m,mode,1) for v in st])

def features(t,rad):
    return np.column_stack((np.log1p(t.area/rad**2),np.log1p(t.aspect),t.circularity,
                            np.log1p(t.radial_rms),np.log1p(t.loops)))

@lru_cache(maxsize=1)
def model():
    return json.loads((S/'logistic.json').read_text())

def learned_view(d,m):
    """Class-balanced logistic score estimates candidate support, not calibrated accuracy."""
    t=d['objects'].copy()
    a=d['measured']
    score=np.full(a.max()+1,np.nan,'f')
    if len(t):
        clf=model()
        logits=(features(t,sampling(m)[2])-clf['mean'])/clf['std']@np.asarray(clf['coef'])+clf['bias']
        score[t.id]=1/(1+np.exp(-np.clip(logits,-40,40)))
    p=score[a]; mask=a*(p>=.5)
    tab,loops=morphology(mask,m.dx)
    state=d['state'].copy();state[(a>0)&(mask==0)]=2
    return dict(d,objects=tab,loops=loops,measured=mask,state=state,probability=p)

def detect2d(st,m,mode='auto',learned=False):
    """Repair unsupported sub-resolution islands only within enclosed candidates."""
    dx,s,rad=sampling(m)
    cc,op,v,path,th=region(st,m,mode=mode)
    holes=ndi.binary_fill_holes(cc>0)&(cc==0)&~op
    changed=0
    if holes.any():
        ids,n=ndi.label(holes)
        dist=core_distance(holes,dx)
        radius=maxima(ids,dist,n+1)
        g=cv2.magnitude(cv2.Sobel(v,-1,1,0),cv2.Sobel(v,-1,0,1))
        high=core.threshold_otsu(g)
        u=cv2.normalize(v,None,0,255,cv2.NORM_MINMAX,dtype=cv2.CV_8U)
        h=high*255/max(1e-8,np.ptp(v))
        edge=(cv2.Canny(u,h/2,h,L2gradient=True)>0)|(g>high)
        evidence=maxima(ids,cv2.dilate(edge.astype('B'),np.ones((3,3),'B')),n+1)
        # Exclude hole components adjoining multiple parent regions.
        hi=cv2.dilate(cc.astype('f'),np.ones((3,3),'B'))
        lo=cv2.erode(np.where(cc>0,cc,cc.max()+1).astype('f'),np.ones((3,3),'B'))
        mx=maxima(ids,hi,n+1);mn=np.full(n+1,cc.max()+1)
        np.minimum.at(mn,ids[holes],lo[holes])
        fix=holes&((radius<rad)&(evidence==0)&(mx==mn))[ids]
        changed=int(fix.sum())
        cc[fix]=mx[ids[fix]]
    l,mk,n=split(cc,v,dx,rad,s,'final')
    selected,t,loops=eligible(l,dx,rad)
    state=np.zeros(l.shape,'B');state[op]=3;state[cc>0]=2;state[selected>0]=1
    assert np.array_equal(cc>0,l>0)
    d=dict(region=cc,markers=mk,instances=l,measured=selected,state=state,objects=t,loops=loops,
           pathway=path,threshold=th,seeds=n,probability=None,recovered_pixels=changed)
    return learned_view(d,m) if learned else d
