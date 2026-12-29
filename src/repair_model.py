"""Native-first repair. Units are micrometres unless named otherwise."""
from repair_trace import *
from phys_model import match
import unittest
G=dict(iou=.70,count=.30,area=.20,max_occupancy=.90,
       fields='11 full native fields and central crops; stability on full planes at 1% auto, all 5 transforms on crops with positive clean reference',
       geometry='all measured must have valid closed contours, finite positive axes and area, no singleton',
       fragmentation='at most 30% more measured instances than resolved parents',
       loss='retain at least 80% of area of multi-scale supported, resolved enclosures; C3 Z217 largest supported parent must remain measurable',
       empty='no full empty pass; both-empty crop stress is unassessable')
def lock():
    rec=dict(gates=G,code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    f=B0/'frozen_indexfix.json'
    if not f.exists():f.write_text(json.dumps(rec,indent=2))
    assert json.loads(f.read_text())==rec
def sampling(m,scale=1.):
    dx=m.dx/scale;p=params[m.key]
    assert dx>0 and np.isclose(m.dx,m.dy)
    # Subpixel sigma is a valid blur, not proof of optical resolution.
    return dx,max(1.,p['sigma']/dx),max(dx,p['width_um']/2)
def denoise(a,m,mode,scale):
    if mode!='auto':return clean(a,m,mode,scale)
    # Guard connected rail plateaus under sparse contamination.
    b=clean(a,m,'auto',scale)
    if (b!=a).mean()<.04:
        for value in [0,m.peak]:
            rail=(a==value).astype('B')
            coherent=cv2.boxFilter(rail,-1,(3,3),normalize=False)>=3
            b[coherent&(rail>0)]=value
    return b
def core_distance(mask,dx):
    # Conservative lower bound on distance to a background pixel square
    d=cv2.distanceTransform(mask.astype('B'),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)
    return np.maximum(d-np.sqrt(.5),0).astype('f')*dx
def maxima(l,d,n):
    r=np.zeros(n);sel=l>0
    np.maximum.at(r,l[sel],d[sel]);return r
def resolve(cc,dx,rad):
    d=core_distance(cc>0,dx);sz=np.bincount(cc.ravel())
    radius=maxima(cc,d,len(sz))
    # One connected seed per half-height core. Ignore shallow side peaks.
    valid=(radius>=rad);valid[0]=False
    cores=(d>=np.maximum(rad,.5*radius[cc]))&valid[cc]
    mk,n=nd.label(cores)
    parent=np.zeros(n+1,int);parent[mk[cores]]=cc[cores]
    count=np.bincount(parent,minlength=len(sz));count[0]=0
    multi=(count>1)[cc]
    l=cc.copy()
    if multi.any():
        b=watershed(-d,mk,mask=multi)
        l[multi]=cc.max()+b[multi]
    # Distance must be recomputed at internal instance boundaries too.
    radii=maxima(l,d,int(l.max())+1)
    if multi.any():
        for i,sl in enumerate(nd.find_objects(l),1):
            if sl and i>cc.max():
                tile=np.pad(l[sl]==i,1)
                radii[i]=core_distance(tile,dx).max()
    return l,radii,valid,cores,d
def repaired(st,m,mode='auto',scale=1.,debug=False):
    idx=len(st)//2;dx,s,rad=sampling(m,scale)
    a=np.stack([denoise(v,m,mode,scale) for v in st]);p=params[m.key]
    if m.Z>1:
        weights=np.exp(-.5*((np.arange(len(a))-idx)*m.dz/p['width_um'])**2)
        u=sum(v.astype('f')*float(w) for v,w in zip(a,weights/weights.sum()))
        sigma=2*s
        def threshold(v):return robust(v,1.)
    else:
        p=dict(p,dx=dx);u=a[idx].astype('f')
        bg=blur(u,24*s)
        u=np.arcsinh((u-bg)/(np.abs(bg)+3*p['noise']))*(-1 if m.key=='C1_Bright' else 1)
        sigma=s
        def threshold(v):return float(core.threshold_otsu(v))
    v=blur(u,sigma);th=threshold(v)
    cc,sz,op=label(v<=th)
    l,radius,valid,cores,d=resolve(cc,dx,rad)
    n=len(radius);parent=np.zeros(n,int);sel=l>0;parent[l[sel]]=cc[sel]
    overlaps=[]
    for mul in [.75,1.25]:
        q=blur(u,sigma*mul)
        overlaps.append(match(cc,sz,*label(q<=threshold(q))[:2]))
    persistence=np.minimum(*overlaps)
    support=valid&(persistence[:len(valid)]>.5)
    # Independent central-plane contrast, without making axial agreement compulsory.
    c=blur(a[idx].astype('f'),s)*(-1 if m.key=='C1_Bright' else 1)
    rim=core.surface(sel);window=np.ones((2*round(2*s)+1,)*2,'B')
    outside=cv2.dilate(c,window)
    def mean(z,b):
        return np.bincount(l[b],weights=z[b],minlength=n)/np.maximum(1,np.bincount(l[b],minlength=n))
    interior=mean(c,sel)
    evidence=mean(outside>interior[l],rim)
    contrast=mean(outside,rim)-interior
    measurable=(radius>=rad)&support[parent]&(evidence>.5)&(contrast>0)
    measurable[0]=False
    # Fit only spatially resolved candidates. Invalid fits remain unresolved.
    obs,curves=morphology(l*measurable[l],dx)
    if len(obs):
        good=np.isfinite(obs[['x_um','y_um','a','b','area','perimeter','radial_rms']]).all(axis=1)&(obs.a>=obs.b)&(obs.b>0)&(obs.area>0)&(obs.perimeter>0)
        if not good.all():
            measurable[obs.id[~good]]=False
            obs,curves=morphology(l*measurable[l],dx)
    body=measurable[l];accepted=l*body
    ids=np.flatnonzero(np.bincount(l.ravel())[1:])+1
    ev=pd.DataFrame(dict(id=ids,parent=parent[ids],radius_um=radius[ids],persistence=persistence[parent[ids]],edge=evidence[ids],contrast=contrast[ids],measurable=measurable[ids]))
    state=np.zeros(l.shape,'B');state[op]=3;state[sel]=2;state[body]=1
    rec=dict(dx=dx,sigma_px=sigma,core_um=rad,threshold=th,frame=op.mean(),uncertain=len(ids)-len(obs),resolved_parents=valid.sum(),supported_pixels=sz[:len(valid)][support].sum(),selected_pixels=body.sum(),markers=nd.label(cores)[1],objects=len(obs),occupancy=body.mean(),single=int((np.bincount(accepted.ravel())[1:]==1).sum()),edge=ev[ev.measurable].edge.mean() if len(obs) else np.nan,changed=(a[idx]!=st[idx]).sum())
    return dict(l=accepted,rec=rec,obs=obs,ev=ev,state=state,all_labels=l,curves=curves,trace=[v,v<=th,cc,d,cores,op] if debug else None)
class Tests(unittest.TestCase):
    def resolve(self,b):
        l,r,v,_,_=resolve(nd.label(b)[0],.25,.75)
        return l,r,v
    def test_single(self):
        for m in cat.values():
            dx,s,r=sampling(m);a=np.zeros((21,21),bool);a[10,10]=True
            self.assertFalse(resolve(nd.label(a)[0],dx,r)[2].any())
    def test_isolated(self):
        a=np.zeros((101,101),bool);a[::5,::5]=True
        self.assertFalse(self.resolve(a)[2].any())
    def test_narrow(self):
        a=np.zeros((70,70),bool);a[6:64,30:32]=True
        l,r,v=self.resolve(a);self.assertTrue(l.any());self.assertFalse(v.any())
    def test_small(self):
        y,x=np.indices((31,31));a=(x-15)**2+(y-15)**2<=5**2
        l,r,v=self.resolve(a);self.assertTrue(v[1]);self.assertEqual(l.max(),1)
        self.assertTrue(np.isfinite(morphology(l,.25)[0].a.iloc[0]))
    def test_irregular(self):
        y,x=np.indices((150,150));a=np.hypot(x-70,y-70)<40+7*np.sin(4*np.arctan2(y-70,x-70))
        l,r,v=self.resolve(a);self.assertTrue(v[1]);self.assertTrue(np.array_equal(a,l>0));self.assertEqual(l.max(),1)
    def test_border(self):
        a=np.zeros((21,21),bool);a[:7,:8]=True
        cc,sz,op=label(a);self.assertFalse(cc.any());self.assertTrue(np.array_equal(op,a))
    def test_flat(self):
        for m in cat.values():
            self.assertEqual(repaired(np.zeros((1,48,48),'uint16'),m)['rec']['objects'],0)
    def test_frame_last_id(self):
        a=np.zeros((20,20),bool);a[4:11,4:11]=True;a[-3:,-3:]=True
        cc,sz,op=label(a)
        l,r,v,_,_=resolve(cc,.25,.5)
        self.assertGreater(len(sz),len(v))
        self.assertEqual(sz[:len(v)][v].sum(),49)
    def test_units(self):
        a=np.zeros((41,41),bool);a[10:31,10:31]=True
        self.assertAlmostEqual(float(core_distance(a,.25).max()),(11-np.sqrt(.5))*.25,places=5)
if __name__=='__main__':
    with (B0/'tests.txt').open('w') as f:result=unittest.TextTestRunner(stream=f,verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests))
    print((B0/'tests.txt').read_text());assert result.wasSuccessful();lock()
