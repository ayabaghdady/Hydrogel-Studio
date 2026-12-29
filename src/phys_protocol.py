from phys_measure import *
from auto_stress import locked
from pathlib import Path
plan=json.loads((root/'configs/physical02.json').read_text(encoding='utf-8-sig'))
def freeze():
    paths=[root/'configs/physical02.json',root/'configs/auto01.json',root/'results/native_adapt/locked.json']+[root/'src'/x for x in ['phys_model.py','phys_measure.py','phys_protocol.py','auto_methods.py','seg_v4.py']]+list((root/'results/auto01').glob('*_lock.json'))
    contents={str(f.relative_to(root)):sha(f) for f in paths}
    dest=R/'frozen.json'
    if not dest.exists():dest.write_text(json.dumps(contents,indent=2))
    assert json.loads(dest.read_text())==contents
def boundary(ref,pred,dx,tol):
    if not ref.any() or not pred.any():return (0.,0.,0.)
    dist=lambda b:cv2.distanceTransform((~b).astype('uint8'),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)
    p=float((dist(ref)[pred]*dx<=tol).mean());r=float((dist(pred)[ref]*dx<=tol).mean())
    return p,r,2*p*r/max(p+r,1e-12)
def masks(ref,pred,dx,tol):
    a=ref>0;b=pred>0;inter=(a&b).sum()
    lp,lr,lf=boundary(core.surface(a),core.surface(b),dx,tol)
    na=np.bincount(ref.ravel());nb=np.bincount(pred.ravel());pairs=[]
    if inter:
        codes,n=np.unique(ref[a&b].astype('int64')*len(nb)+pred[a&b],return_counts=True)
        for c,h in zip(codes,n):
            x,y=divmod(c,len(nb));iou=h/(na[x]+nb[y]-h)
            if iou>.5:pairs.append((x,y))
    nr=(na[1:]>0).sum();nt=(nb[1:]>0).sum()
    return dict(iou=inter/max(1,(a|b).sum()),dice=2*inter/max(1,a.sum()+b.sum()),bp=lp,br=lr,bf=lf,matched=len(pairs),instance_f1=2*len(pairs)/max(1,nr+nt),dn=abs(nr-nt)/max(1,nr),da=abs(float(a.sum())-b.sum())/max(1,a.sum()),ref_n=nr,n=nt),pairs
def corrupt(st,m,rate):
    rng=np.random.default_rng(seed+rate)
    a=st.copy()
    for plane in a:
        idx=rng.choice(plane.size,round(rate/100*plane.size),replace=False)
        plane.flat[idx]=rng.integers(2,size=len(idx))*m.peak
    return a
def median(a):return np.stack([cv2.medianBlur(x,3) for x in a])
def stress(st,m):
    yield 'low',st,.9,1.
    yield 'high',st,1.1,1.
    yield 'median1',median(corrupt(st,m,1)),1.,1.
    clip=lambda x:np.clip(x,0,m.peak).astype('uint16')
    yield 'contrast',clip(.8*st+.2*np.median(st)),1.,1.
    yield 'light',clip(st*np.linspace(.85,1.15,st.shape[-1])),1.,1.
    yield 'rot90',np.rot90(st,axes=(1,2)).copy(),1.,1.
    yield 'translate',np.pad(st,((0,0),(9,0),(13,0)),mode='reflect')[:,:-9,:-13].copy(),1.,1.
    yield 'scale',np.stack([cv2.resize(x,None,fx=.8,fy=.8,interpolation=cv2.INTER_AREA) for x in st]),1.,.8
def align(l,p,kind):
    if kind=='rot90':p=np.rot90(p,-1)
    if kind=='translate':l=l[:-9,:-13];p=p[9:,13:]
    if kind=='scale':p=cv2.resize(p.astype('f'),l.shape[::-1],interpolation=cv2.INTER_NEAREST).astype(l.dtype)
    return np.ascontiguousarray(l),np.ascontiguousarray(p)
def classical(st,m,scale=1.):
    # Input methods act only on the central image.
    pre=prepare(st,m,core.methods,scale=scale)
    lock=locked(dict(key=m.key))
    for k in core.methods:
        d=lock[k];res=segment(pre,k,d['f'],m,scale,d['neck'])
        yield k,res['labels'],res['wall'] if k in ['Sobel','Canny'] else core.surface(~res['wall'])
def eligible(d):
    return d['n']>0 and d['area']<=gates['max_enclosed_fraction']
def process(job):
    key,z,role=job;m=cat[key];tag=f'{key}_{z}_{role}'
    dest=R/(tag+'_stress.csv')
    if dest.exists():return
    if role.startswith('crop'):
        t=next(t for t in meta if t['name']==key+'_'+role[-1])
        st=get(t)
    else:st=stack(m,z)
    a=signal(st,m);l=a['labels']*a['body'];rows=[]
    if role.startswith('crop'):ok=bool(support(t,a)['manual_ok'])
    else:ok=True
    for kind,other,f,s in stress(st,m):
        b=signal(other,m,s,f);ref,pred=align(l,b['labels']*b['body'],kind)
        d,_=masks(ref,pred,m.dx,params[key]['sigma'])
        rows.append(dict(tag=tag,role=role,kind=kind,key=key,z=z,area=a['area'],**d,passed=bool(eligible(a) and eligible(b) and ok and acceptable(a,d))))
    np.savez_compressed(R/(tag+'.npz'),labels=a['labels'],persistent=l,open_network=a['opened'],wall=a['wall'])
    a['ev'].to_csv(R/(tag+'_evidence.csv'),index=False)
    obs,curves=morphology(l,m.dx)
    obs.to_csv(R/(tag+'_objects.csv'),index=False)
    np.savez_compressed(R/(tag+'_contours.npz'),**curves)
    pd.DataFrame(rows).to_csv(dest,index=False)
    print(tag,a['n'],[r['kind'] for r in rows if not r['passed']],flush=True)
jobs=[(k,z,role) for role in ['dev','assessment'] for k,zs in plan[role].items() for z in zs]+[(t['key'],t['z'],'crop'+t['name'][-1]) for t in meta]
if __name__=='__main__':
    freeze();test()
    with ThreadPoolExecutor(2) as pool:list(pool.map(process,jobs))
