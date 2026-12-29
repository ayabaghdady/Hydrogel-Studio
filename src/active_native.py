"""Bounded RF development round. No directory-wide label discovery, no validation fit."""
from sparse_review_policy import sparse,check_split
from paired_review_check import cat,meta,schedule,ML,H,root,sha,params,v,nd,np,pd,cv2,json,tifffile,core
from editor_assets import runs,encode
from hyb_classical import smooth,barriers
import base64
from PIL import Image,ImageDraw
O=ML/'active01'
O.mkdir(exist_ok=True)
from active_forest import fit,votes,scalar
F=ML/'editor_v2/features'
files=['C1_Bright_0_review_1797613012276.json','C1_DsRed_0_review_1797610261820.json']
seed=20261218
fields=[t for t in meta if t['name'].endswith('_0')]
names=['smoothed_rank','local_rank','edge_rank','texture_rank','lap_rank','context_rank']
def rank(x):
    # Within-plane empirical ranks. Sample a regular grid for the CDF.
    ref=np.sort(x[::4,::4].ravel())
    return np.searchsorted(ref,x).astype('f')/len(ref)
def predictors(raw,p,sign,peak,maps=None):
    a=raw.astype("f")/peak
    s=p['sigma']/p['dx']
    if maps is None:
        rel=smooth(raw,p);g=core.gradient(rel,(p['dx'],)*2)[0]
        u=nd.gaussian_filter(a,s);gy,gx=np.gradient(u,p['dx'])
        lap=np.gradient(gy,p['dx'],axis=0)+np.gradient(gx,p['dx'],axis=1)
        texture=np.sqrt(nd.gaussian_filter((a-u)**2,2*s))
    else:
        u,rel,g,lap,texture=[maps[k] for k in ['mean1','relative','gradient','lap1','texture']]
    return np.stack([rank(x) for x in [sign*u,sign*rel,g,texture,sign*lap,sign*nd.gaussian_filter(a,6*s)]],-1)
def predict(model,m,stack,maps=None):
    a=stack[len(stack)//2].astype('f')/m.peak
    p=params[m.key];sign=-1 if m.key=='C1_Bright' else 1
    X=predictors(stack[len(stack)//2],p,sign,m.peak,maps)
    r=votes(model,X)
    if len(stack)==1:return r,r
    # Compare predictions on nearest planes. Attenuate axial votes with spacing.
    w=np.exp(-.5*(m.dz/p['width_um'])**2)
    adj=[votes(model,predictors(z,p,sign,m.peak)) for z in [stack[0],stack[-1]]]
    return r,(r+w*(adj[0]+adj[1]))/(1+2*w)
def full_stream(model,write,jobs=None):
    """Explicit invocation only. Cache one plane of votes on either side. Sink must checkpoint by source, C and Z."""
    cache={}
    for job in (schedule() if jobs is None else jobs):
        m=cat[job['key']];z=job['z'];p=params[m.key]
        keys=[(m.key,k) for k in range(max(0,z-1),min(m.Z,z+2))]
        cache={k:cache[k] for k in keys if k in cache}
        for k in keys:
            if k not in cache:cache[k]=predict(model,m,[v.read_one(m,k[1])])[0]
        w=np.array([1 if k[1]==z else np.exp(-.5*(m.dz/p['width_um'])**2) for k in keys])
        prob=sum(float(t)*cache[k] for t,k in zip(w,keys))/float(w.sum())
        assert prob.shape==(m.Y,m.X)
        write(job,prob)
def audit(t):
    name=t['name'];m=cat[t['key']];p=params[m.key]
    assert p['dx']==m.dx==m.dy
    x,y,z=t['x'],t['y'],t['z']
    zs=[z] if m.Z==1 else [z-1,z,z+1]
    stack=[v.read_one(m,h)[y:y+1024,x:x+1024].copy() for h in zs]
    a=stack[len(stack)//2]
    path=F/(name+'.npz')
    assert sha(path)==pd.read_csv(F/'index.csv').set_index('name').loc[name,'archive_sha']
    with np.load(path) as f:maps={k:f[k] for k in f.files}
    assert all(x.shape==a.shape and np.isfinite(x).all() for x in maps.values())
    assert np.array_equal(a,maps['DN']) and sha(ML/'native'/(name+'.tif'))==t['sha']
    rel=smooth(a,p);bars,g=barriers(rel,p)
    assert np.array_equal(rel,maps['relative']) and np.array_equal(g,maps['gradient'])
    with np.load(H/(name+'.npz')) as file:
        assert np.array_equal(file['native'],a)
        for k,b in bars.items():
            assert np.array_equal(b,file[k+'_barrier']) and np.array_equal(file[k+'_labels']>0,file[k+'_enclosed'])
    return stack,maps
def train():
    check_split({'development':[t['name'] for t in fields]})
    docs=[root/'data/annotations'/n for n in files]
    data=[sparse(f) for f in docs]
    rng=np.random.default_rng(seed);xs=[];ys=[];rows=[]
    for k,(c,b,use) in enumerate(data):
        t=fields[k];m=cat[t['key']];p=params[m.key]
        assert json.loads(docs[k].read_text())['name']==t['name']
        other=data[1-k][0]
        bad=((c==1)&(other==2))|((c==2)&(other==1))
        # Conservative review exclusion of unmatched and high-conflict objects.
        use &= ~np.isin(b,[[2,3,7],[9,7,5]][k])
        use &= ~nd.binary_dilation(bad,iterations=3)
        stack,maps=audit(t);a=stack[0]
        sign=-1 if k==0 else 1
        X=predictors(a,p,sign,m.peak,maps)
        np.testing.assert_array_equal(X,predictors(a,p,sign,m.peak))
        for cls in [1,2]:
            ok=nd.binary_erosion(use&(c==cls),iterations=2)
            loc=np.flatnonzero(ok)
            take=rng.choice(loc,12000,replace=False)
            xs.append(X.reshape(-1,len(names))[take]);ys.extend([cls]*len(take))
            rows.append([t['key'],cls,len(loc),len(take),np.median(a[ok]),sha(docs[k])])
    pd.DataFrame(rows,columns='key class eligible sampled median_DN sha256'.split()).to_csv(O/'training.csv',index=False)
    cv2.setRNGSeed(seed);cv2.setNumThreads(1)
    X=np.concatenate(xs)
    rf=fit(X,ys,seed)
    np.save(O/'forest.npy',rf)
    rf=np.load(O/'forest.npy')
    np.testing.assert_allclose(votes(rf,X[::83]),[scalar(rf,x) for x in X[::83]],atol=1e-6)
    return rf
def execute():
    rf=train()
    for t in fields:
        name=t['name'];m=cat[t['key']]
        stack,maps=audit(t)
        r,q=predict(rf,m,stack,maps)
        assert np.isfinite(q).all() and q.min()>=0 and q.max()<=1
        np.savez_compressed(O/(name+'.npz'),raw=r,context=q.astype('f'))
        print(name,float((q>.5).mean()),float((np.abs(q-.5)<.1).mean()),flush=True)
if __name__=='__main__':execute()
