"""Prespecified follow-up to the weak-signal and open-rim failures in pilot A."""
from p2_data import *
from p2_trials import phantom,shapes
# Middle plane slab locations selected from the Phase 1 expert-review images.
blocks={'C2_AF555':(871,1499,512),'C2bis_AF555':(354,1503,384),'C3_AF555':(964,938,384)}

def field(m,dim):
    if dim==2:return inputs(m)
    cx,cy,w=blocks[m.key]
    x,y=cx-w//2,cy-w//2
    z=m.Z//2
    with v.czifile.CziFile(str(root/m.source)) as c:
        a=np.stack([v.read(c,m,j)[y:y+w,x:x+w].copy() for j in range(z-6,z+7)])
    return a,(m.dz,m.dy,m.dx),dict(key=m.key,x=x,y=y,z=z,first=z-6,last=z+6,width=w,
        dx=m.dx,dy=m.dy,dz=m.dz,sha256=hashlib.sha256(a.tobytes()).hexdigest())

def adjusted(im,sp,sig,ns,method,gap):
    # Compress dynamic range relative to measured background noise.
    b=np.log1p(np.maximum(im.astype('f')-np.percentile(im,10),0)/(3*ns))
    r=detect(b,sp,sig,method,gap=gap)
    # Reject narrow fragments below one observed profile-width scale.
    support=r['region']|r['partial']
    if support.any():
        ids,n=nd.label(support)
        radii=nd.maximum(distance(support,sp),ids,np.arange(n+1))
        ok=radii[ids]>=6*sig
        r['uncertain'] |= support & ~ok
        r['region'] &=ok
        r['partial'] &=ok
        lut=np.unique(np.where(ok,r['labels'],0),return_inverse=True)[1]
        r['labels']=lut.reshape(support.shape).astype('i')
        r['boundary']=surface(r['region'])
    return r

def bundle(method,d):
    code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:10]
    return d/('review_'+code)

def review(method,d):
    base=bundle(method,d)
    pieces=[]
    for dim in [2,3]:
        for m in catalog().itertuples():
            if dim==3 and m.Z==1:continue
            folder=base/f'{dim}D'/m.key
            report=folder/'summary.csv'
            if not report.exists():
                a,sp,loc=field(m,dim)
                sig,k,sc,med=profile(m)
                rows=[]
                ns=sc/2
                contrast=np.percentile(a,99.5)-np.percentile(a,10)
                if contrast<5*ns:raise ValueError(('insufficient contrast',m.key,dim,contrast/ns))
                b=pre(a,'Bilateral',m.peak,k,sc,med,sig/m.dx)
                for name,im,gap in [('no_bridge',b,0),('review',b,3),('raw_control',a,3)]:
                    r=adjusted(im,sp,sig,ns,method,gap)
                    ok=r['region']|r['partial']
                    if not gap:baseline=ok.copy()
                    rows.append(dict(method=method,mode=f'{dim}D',variant=name,**loc,contrast_noise=contrast/ns,
                        radius_um=6*sig,gap_um=gap*sig,**summarize(r),
                        changed_vs_unbridged_pct=100*np.mean(ok!=baseline)))
                    if name=='review':
                        arrays={k1:r[k1] for k1 in ('wall','accessible','partial','edge','region','added','uncertain')}
                        compressed(folder/'review.npz',**arrays,labels=r['labels'].astype('uint32'),
                            bridge_sensitive=ok^baseline)
                        del arrays
                    del r
                write(pd.DataFrame(rows),report)
                print(method,dim,m.key,[(round(q['closed_pct'],2),q['instances'],q['partial_instances']) for q in rows],flush=True)
            pieces.append(pd.read_csv(report))
    frame=pd.concat(pieces,ignore_index=True)
    write(frame,base/'summary.csv')
    return frame

if __name__=='__main__':
    for method in sys.argv[1:] or methods:review(method,begin(method))

