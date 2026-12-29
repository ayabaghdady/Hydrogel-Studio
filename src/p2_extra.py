"""Supplementary context, open-neck tests and follow-up validation."""
from p2_review import *
from p2_trials import corrupt,transforms

def extra_dir(method,d):
    return bundle(method,d)/('checks_'+hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:10])

def neck(net,sp,radius):
    # Physical probe with open faces. Partition by accessibility after erosion.
    # This is a conservative core only, never a recovered pore volume.
    dist=distance(net,sp)
    core=net&(dist>=radius)
    ids,n=nd.label(core)
    side=frame_ids(ids,[1,2])
    keep=np.ones(n+1,bool);keep[0]=False;keep[side]=False
    labs,count=nd.label(keep[ids])
    return labs,count

def supplement(method,d):
    parent=bundle(method,d)
    dest=extra_dir(method,d)
    dest.mkdir(exist_ok=True,parents=True)
    if not (dest/'context.csv').exists():
        m=next(q for q in catalog().itertuples() if q.key=='C3_AF555')
        sig,k,col,med=profile(m)
        a=v.read_one(m,m.Z//2)
        b=pre(a,'Bilateral',m.peak,k,col,med,sig/m.dx)
        r=adjusted(b,(m.dy,m.dx),sig,col/2,method,3)
        compressed(dest/'context.npz',labels=r['labels'].astype('uint32'),wall=r['wall'],added=r['added'],uncertain=r['uncertain'])
        write(pd.DataFrame([dict(method=method,**summarize(r))]),dest/'context.csv')
        del r,a,b
    if not (dest/'cores.csv').exists():
        rows=[]
        for m in catalog().itertuples():
            if m.Z==1:continue
            sig=profile(m)[0]
            with np.load(parent/'3D'/m.key/'review.npz') as res:
                net=~res['wall']
                access=res['accessible']
            for level in [6,12]:
                labels,n=neck(net,(m.dz,m.dy,m.dx),sig*level)
                rows.append(dict(method=method,key=m.key,radius_um=sig*level,cores=n,
                      core_pct=100*(labels>0).mean(),open_core_pct=100*((labels>0)&access).mean()))
                if level==6:compressed(dest/(m.key+'_cores.npz'),labels=labels.astype('uint32'))
        write(pd.DataFrame(rows),dest/'cores.csv')
    if not (dest/'adjusted.csv').exists():
        m=next(q for q in catalog().itertuples() if q.key=='C2_AF555')
        sig,k,col,med=profile(m)
        rows=[]
        for dim in [2,3]:
            for shape in shapes:
                for condition in (transforms if dim==2 else ['base']):
                    a,truth,sp=phantom(shape,condition,dim==3)
                    # Inversion of contrast is specified by the phantom, never inferred.
                    b=pre(a,'Bilateral',m.peak,k,col,med,sig/m.dx)
                    if condition in ['reverse','filled']:b=b.max()-b
                    r=adjusted(b,sp,sig,col/2,method,3)
                    rows.append(dict(method=method,dim=dim,shape=shape,condition=condition,
                                **validate(r,truth,sp)))
        write(pd.DataFrame(rows),dest/'adjusted.csv')
    return dest

if __name__=='__main__':
    for method in sys.argv[1:] or methods:
        print(supplement(method,begin(method)),flush=True)

