"""One locked holdout. Geometry is generated without detection or selection feedback."""
from final_dev import *
from auto_methods import prepare,segment
from pathlib import Path
import json
policy=dict(seed=9026151,replicates=3,scenes=3,adopt='Adaptive if pooled clean F1 exceeds Watershed, 10% auto F1 exceeds median Watershed and clean mean absolute occupancy relative error does not increase. Otherwise original Watershed.',default='auto',fallback='Watershed')
def freeze_rules():
    paths0=[Path('src')/x for x in ['final_model.py','final_hold.py','final_dev.py','eval_metrics.py','auto_methods.py']]+list(D.glob('*_0_lock.json'))+list(paths.values())
    record=dict(policy=policy,files={str(x):hashlib.sha256(x.read_bytes()).hexdigest() for x in paths0})
    file=F/'freeze.json'
    if not file.exists():file.write_text(json.dumps(record,indent=2))
    assert json.loads(file.read_text())==record
def simulate(j,i):
    m=cat[fields[j]['key']]
    rng=np.random.default_rng(policy['seed']+j*47+i)
    z=0 if j<2 else [[],[],[66,113,142],[34,71,97],[152,193,271]][j][i]
    src=stack(m,z)
    n=320;y,x=np.indices((n,n));lab=np.zeros((n,n),'i')
    # Randomly permuted lattice and rotated paired lobes in disjoint cells.
    places=rng.permutation([(52+102*a,50+97*b) for a in range(3) for b in range(3)])
    names0=[];weak=np.ones((n,n))
    for k,(cx,cy) in enumerate(places):
        cx+=rng.integers(-4,5);cy+=rng.integers(-4,5)
        t=rng.uniform(0,np.pi)
        u=(x-cx)*np.cos(t)+(y-cy)*np.sin(t);v=(y-cy)*np.cos(t)-(x-cx)*np.sin(t)
        if k in [0,1]:
            radius=rng.uniform(15,20);gap=radius*.94 if k==0 else radius+4
            pair=((abs(u)-gap)**2+v*v<=radius**2)
            if k:pair|=(abs(v)<rng.uniform(3,6))&(abs(u)<=gap)
            for side in [u<0,u>=0]:
                names0.append('linked' if k else 'touching');lab[pair&side]=len(names0)
        else:
            a=rng.uniform(24,38);b=a
            if k in [2,3]:b*=rng.uniform(.48,.8)
            if k==4:b*=rng.uniform(.22,.37)
            if k==5:a=b=rng.uniform(6,13)
            r=np.hypot(u/a,v/b)
            if k in (6,7):r+=.13*np.cos(4*np.arctan2(v,u))+.07*np.sin(7*np.arctan2(v,u))
            names0.append(['ellipse','weak','elongated','small','irregular','irregular','circle'][k-2])
            lab[r<=1]=len(names0)
            if k==3:weak[(abs(x-cx)<44)&(abs(y-cy)<44)]=rng.uniform(.4,.65)
    partial=(x-318)**2+(y-143)**2<10**2
    exterior=y>=305+4*np.sin(x/25)
    assert not np.any((lab>0)&(partial|exterior)) and np.unique(lab).size==12
    p=params[m.key];s=p['sigma']/m.dx;frames=[]
    base=rng.uniform(*[(.02,.16),(.23,.52),(.68,.95)][i])
    drift=rng.uniform(-.17,.17)
    for h,plane in enumerate(src):
        a=plane.astype('f')
        q=np.percentile(a,[10,35,90,98])
        lo,hi=(q[0],q[2]) if j<2 else (q[1],q[3])
        off=round((h-1)*m.dz/m.dx) if j>=2 else 0
        body=np.roll((lab>0)|partial,off,axis=0)
        dist=nd.distance_transform_edt(~body)
        u=(base+(1-base)*np.exp(-.5*((dist-1.6*s)/(1.9*s))**2))*(~body)*weak
        u[exterior]=0
        if j==0:u=1-u
        src0=a[190:190+n,240:240+n]
        bg=cv2.blur(src0,(55,55));noise=np.clip(src0-blur(src0,s),-3*p['noise'],3*p['noise'])
        v=lo+(hi-lo)*(blur(u.astype('f'),s)+drift*(x/n-.5))+bg-np.median(bg)+np.roll(noise,17*i,axis=1)
        frames.append(np.clip(np.rint(v),0,m.peak).astype('uint16'))
    return np.stack(frames),lab,partial,exterior,names0,z
def classical0(st,m,k,scale=1):
    pre=prepare(st,m,[k],scale=scale);lock=locked(dict(key=m.key))[k]
    return segment(pre,k,lock['f'],m,scale,lock['neck'])
def predict(st,m,k,mode,scale=1):
    if k=='Adaptive':return prediction(st,m,mode,scale=scale)
    a=median(st) if mode=='median' else st
    d=classical0(a,m,k,scale);return d['labels']*d['body']
def noisy(st,m,r,seed0):
    a=st.copy();rng=np.random.default_rng(seed0)
    for plane in a:
        idx=rng.choice(plane.size,round(plane.size*r/100),replace=False);plane.flat[idx]=rng.integers(2,size=len(idx))*m.peak
    return a
def db(a,b,m):
    i=len(a)//2
    mse=np.mean((a[i].astype(float)-b[i])**2)
    return 10*np.log10(float(m.peak)**2/mse) if mse else np.inf
def hold(job):
    j,i=job;m=cat[fields[j]['key']]
    dest=F/'holdout'/f'{m.key}_{i}';dest.mkdir(parents=True,exist_ok=True)
    if (dest/'scores.csv').exists():return
    st,gt,partial,exterior,sh,z=simulate(j,i)
    np.savez_compressed(dest/'truth.npz',st=st,labels=gt,partial=partial,exterior=exterior,shapes=sh)
    ref=measure(gt,m.dx);ref[1].assign(shape=sh).to_csv(dest/'truth.csv')
    rows=[];pairs=[];hits=[];pred={}
    def add(l,k,r,mode,rep,b,a,edge=None):
        meta=dict(case=dest.name,key=m.key,z=z,method=k,rate=r,mode=mode,rep=rep,input_db=db(st,b,m),db=db(st,a,m),reference='truth')
        score,detail,match0=compare_one(gt,l,ref,measure(l,m.dx),core.surface(l>0) if edge is None else edge,core.surface(gt>0),m,meta,sh)
        score.update(partial_included=(l[partial]>0).mean(),exterior_included=(l[exterior]>0).mean())
        rows.append(score);pairs.extend(detail)
        for ii,name in enumerate(sh,1):hits.append(dict(**meta,shape=name,id=ii,hit=ii in dict(match0)))
    for k,l,e in run_methods(st,m):
        add(l,k,0,'raw',0,st,st,e);pred[k]=l
    for r in rates:
        for rep in range(3 if r else 1):
            b=noisy(st,m,r,policy['seed']+10000+j*1000+i*100+rep*10+rates.index(r))
            for mode in ['raw','median','auto']:
                a=b if mode=='raw' else median(b) if mode=='median' else np.stack([clean(v,m,'auto') for v in b])
                for k in (['Adaptive'] if mode=='auto' or (not r and mode=='raw') else ['Adaptive','Watershed','Otsu']):
                    l=predict(b,m,k,mode)
                    add(l,k,r,mode,rep,b,a)
                    if not r and mode=='auto':pred[k]=l
    np.savez_compressed(dest/'clean.npz',**pred)
    pd.DataFrame(pairs).to_csv(dest/'matched.csv',index=False)
    pd.DataFrame(hits).to_csv(dest/'hits.csv',index=False)
    pd.DataFrame(rows).to_csv(dest/'scores.csv',index=False);print(dest.name,flush=True)
def choose():
    d=pd.concat([pd.read_csv(x) for x in (F/'holdout').glob('*/scores.csv')])
    assert len(d)==15*140
    def stats(k,r,mode):
        a=d[(d.method==k)&(d.rate==r)&(d['mode']==mode)]
        assert len(a)==(45 if r else 15)
        return [2*a.tp.sum()/(2*a.tp.sum()+a.fp.sum()+a.fn.sum()),a.err_occupancy.mean()]
    ac=stats('Adaptive',0,'auto');wc=stats('Watershed',0,'raw')
    an=stats('Adaptive',10,'auto');wn=stats('Watershed',10,'median')
    selected='Adaptive' if ac[0]>wc[0] and an[0]>wn[0] and ac[1]<=wc[1] else 'Watershed'
    record=dict(selected=selected,adaptive=ac,watershed=wc,adaptive10=an,watershed10=wn)
    print(record);(F/'selection.json').write_text(json.dumps(record,indent=2))
    d.to_csv(F/'holdout.csv',index=False)
if __name__=='__main__':
    freeze_rules()
    with ProcessPoolExecutor(5) as pool:list(pool.map(hold,[(j,i) for j in range(5) for i in range(3)]))
    choose()
