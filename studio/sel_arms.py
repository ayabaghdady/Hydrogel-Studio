"""Paired AF diagnostic. Retain all original labels as observations."""
from studio.sel_distance import *
from studio.bt_planar import compete
from mod_trace import nt
def af(st,m,scale=1,prepared=True):
    a=st if prepared else (filtered(st,m,'auto') if scale==1 else np.stack([guard(x,m,scale) for x in st]))
    d=run0(a,m,scale,mode='raw')
    dx,s,r=sampling(m,scale)
    _,_,v,route,t=region(a,m,scale,mode='raw')
    l=d['measured'];out=l.copy()
    # Test continued enclosure after an extra acquisition-scale smoothing.
    u=blur(v,s)
    cc,_,_=label(u<=t)
    x,y,vv,frac=overlap(l,cc)
    good=np.zeros(int(l.max())+1,bool)
    if len(x):
        n=np.bincount(l.ravel());b=np.bincount(cc.ravel())
        common=vv*(n[x]+b[y])/(1+vv)
        good[x[common>n[x]/2]]=True
    persistent=np.where(good[l],l,0)
    # Merge a weak seam only if it crosses a wide neck and has no supporting intensity ridge.
    dist=core_distance(d['region']>0,dx)
    heights=maxima(l,dist,int(l.max())+1)
    g=cv2.magnitude(cv2.Sobel(v,-1,1,0),cv2.Sobel(v,-1,0,1))
    cut=core.threshold_otsu(g[::4,::4])
    seams={}
    for ids,p,q in [(out,dist,g),(out.T,dist.T,g.T)]:
        hit=(ids[1:]>0)&(ids[:-1]>0)&(ids[1:]!=ids[:-1])
        for i,j,z,h in zip(ids[1:][hit],ids[:-1][hit],np.minimum(p[1:][hit],p[:-1][hit]),np.maximum(q[1:][hit],q[:-1][hit])):
            seams.setdefault((min(i,j),max(i,j)),[]).append((z,h))
    lut=np.arange(int(l.max())+1,dtype='i')
    for (i,j),vals in seams.items():
        z,h=np.array(vals).T
        if np.max(z)>=min(heights[i],heights[j])/2 and np.median(h)<cut:lut[lut==lut[j]]=lut[i]
    out=eligible(lut[out],dx,r)[0]
    return dict(Persistence=persistent,Seam=out)

def planar(st,m):
    dx,s,r=sampling(m)
    base=run0(st,m,mode='raw')['measured']
    other,aux=compete(st,m)
    out=base.copy()
    # Lumen evidence relative to calibrated local background. Do not erode all walls.
    v=aux['normalized'];g=aux['gradient']
    wall=aux['markers']==2
    ridge=(g>=threshold_otsu(g))&(v>0)
    # Disagreement requires connected material evidence reaching the disputed rim.
    exterior=(other==0)&(base==0)
    solid=ndi.binary_propagation(wall&exterior,mask=wall|ridge)
    if m.key=='C1_Bright':
        source=base
    else:
        source=other
        overlap_ids=np.bincount(other[base>0],minlength=int(other.max())+1)>0
    pad=round(r/dx)+2
    for i,sl in enumerate(ndi.find_objects(source),1):
        if not sl:continue
        roi=tuple(slice(max(0,a.start-pad),min(a.stop+pad,b)) for a,b in zip(sl,v.shape))
        q=source[roi]==i
        if m.key=='C1_Bright':
            # Only withdraw competing wall signal if the residual is a single connected lumen.
            t=q&~(solid[roi]&(other[roi]==0))
            if ndi.label(t)[1]==1 and ndi.label(~q)[1]==ndi.label(~t)[1] and np.median(v[roi][t])<0:
                out[roi][q&~t]=0
        elif not overlap_ids[i] and not (ndi.binary_dilation(q)&(base[roi]>0)).any():
            # Restrict added interiors to the calibrated low-signal side of the ridge.
            u=v[roi];t=q&~solid[roi]&(u<0)
            y=ndi.label(t)[0];j=np.bincount(y[t]).argmax() if t.any() else 0
            if not j:continue
            t=y==j
            if not (aux['markers'][roi][t]==1).any():continue
            outer=(ndi.distance_transform_edt(~t)<=r/dx)&~t
            if np.median(u[outer])>np.percentile(u[t],75) and np.median(u[core.surface(t)])>np.median(u[t]):
                out[roi][t]=base.max()+i
    return dict(Contrast=eligible(out,dx,r)[0])
def worker(job):measure_run('contrast' if job[0]<2 else 'af',job,planar if job[0]<2 else af)
if __name__=='__main__':
    import sys
    lock=S/'arms.json'
    obj={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in [Path(__file__),Path('studio/sel_distance.py'),Path('studio/bt_planar.py')]}
    if not lock.exists():lock.write_text(json.dumps(obj))
    assert json.loads(lock.read_text())==obj
    jobs=[(j,-1) for j in [0,1,4,2,3]] if sys.argv[1]=='native' else [(j,h) for h in range(9) for j in range(5)]
    with ProcessPoolExecutor(2) as pool:list(pool.map(worker,jobs))
