from studio.final_engine import *
from studio.voltest import synth,calc,run as vol
import final_hold as sim
from eval_cases import run_methods
from studio.recovery import recover
from concurrent.futures import ProcessPoolExecutor
def trial(job):
    j,dim,native=job;k=fields[j]['key'];m=cat[k]
    p=D/f'test{dim}_{k}_{native}.csv'
    if p.exists():return pd.read_csv(p)
    z=[0,0,124,104,245][j]
    sim.policy['seed']=829711
    s=np.array([m.dz,m.dy,m.dx])
    if dim==2 and not native:a,truth,*_=sim.simulate(j,0)
    else:
        n=1 if dim==2 else 9
        a=stack(m,z,n)
        w=160 if dim==2 else 48
        a=a[:,650-w:650+w,840-w:840+w].copy()
        if dim==3 and not native:
            a,truth,ch=synth(a,s,827219+j);por=((truth>0)|ch).mean()
    refs={};rows=[]
    for rate in [0,1,5,10,20,30,50]:
        for rep in range(2 if rate else 1):
            seed=201000+rate*100+10*j+rep
            b=noisy(a,m,rate,seed)
            for mode in ('auto','raw'):
                h=dict(key=k,z=z if native or dim==3 else 'sim',native=native,dim=dim,rate=rate,seed=seed,mode=mode)
                if dim==2:
                    v=filtered(b,m,mode)
                    d=run0(v,m,mode='raw')
                    preds={'Modular':d['measured'],'Local':correction(v,m,d,False)['measured'],'Maps':correction(v,m,d,True)['measured']}
                    if not native and mode=='auto':
                        preds.update({name:l for name,l,e in run_methods(v,m)})
                        preds['Recovery']=recover(v,m,d)[1]['measured']
                    for name,l in preds.items():
                        if rate==0:refs[name,mode]=l if native else truth
                        ref=refs[name,mode]
                        rec,_,pairs=compare_one(ref,l,measure(ref,m.dx),measure(l,m.dx),core.surface(l>0),core.surface(ref>0),m,dict(h,method=name,input_db=db(a,b,m),db=db(a,v,m)),[])
                        if name=='Modular':base=set(i for i,_ in pairs);fp=rec['fp']
                        if not native:rec.update(gained=len(set(i for i,_ in pairs)-base),lost=len(base-set(i for i,_ in pairs)),delta_fp=rec['fp']-fp)
                        rows.append(rec)
                else:
                    d=vol(b,s,m.peak,'blind' if mode=='auto' else 'none')
                    l=d['labels'];q=d['summary']['porosity']
                    if not rate:refs[mode]=(l,q) if native else (truth,por)
                    ref,x=refs[mode];rec=calc(ref,l,s)
                    rec.update(tp=round(rec['recall']*rec['ref']) if rec['ref'] else 0)
                    rec.update(fp=rec['count']-rec['tp'],fn=rec['ref']-rec['tp'])
                    rows.append(dict(h,method='Volume',input_db=psnr(a,b,m.peak),db=psnr(a,d['processed'],m.peak),porosity_error=abs(q-x)/x if x else np.nan,**rec))
    out=pd.DataFrame(rows);out.to_csv(p,index=False);print(job,flush=True)
    return out
if __name__=='__main__':
    f=D/'freeze.json'
    rec={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path('studio/final_engine.py'),Path('studio/final_eval.py'),P/'weights.npy',Path('src/mod_model.py')]}
    if not f.exists():f.write_text(json.dumps(rec))
    assert json.loads(f.read_text())==rec
    jobs=[(j,d,b) for d in [2,3] for b in [False,True] for j in range(0 if d==2 else 2,5)]
    with ProcessPoolExecutor(2) as pool:a=pd.concat(pool.map(trial,jobs))
    a.to_csv(D/'validation.csv',index=False)
