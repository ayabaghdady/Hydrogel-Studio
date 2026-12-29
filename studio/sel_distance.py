"""Isolated controlled change to the distance field consumed by Modular split."""
from studio.bt_probe import *
from studio.qa_frozen import generate
import types
S=OUT/'selective';S.mkdir(exist_ok=True)
def exact(q,h):
    return (np.maximum(ndi.distance_transform_edt(q)-np.sqrt(.5),0)*h).astype('f')
stable_split=types.FunctionType(split.__code__,dict(split.__globals__,core_distance=exact))
stable=types.FunctionType(run0.__code__,dict(run0.__globals__,split=stable_split),argdefs=run0.__defaults__)
def get_case(j,h):
    k=list(cat)[j];m=cat[k]
    if h<0:return stack(m,Z[j]),None
    if h<9:
        p=(A/f'sim{h}_{k}' if h<6 else B/f'fresh_{k}_{h}')/'truth.npz'
        with np.load(p) as f:return f['stack'],f['labels']
    sim.policy['seed']=102671432+10000*h
    a,gt,partial,exterior,sh,z=generate(j,h%3)
    return a,gt
def group(h):return 'native' if h<0 else 'regression' if h<6 else 'fresh' if h<9 else 'unseen'
def hash_array(x):return hashlib.sha256(x.tobytes()).hexdigest()
def measure_run(name,job,predict):
    j,h=job;k=list(cat)[j];m=cat[k];g=group(h)
    p=S/name/f'{g}_{k}_{h}';p.mkdir(parents=True,exist_ok=True)
    if (p/'scores.csv').exists():return
    a,gt=get_case(j,h)
    if h>=9:np.savez_compressed(p/'case.npz',stack=a,truth=gt)
    refs={};rows=[]
    prior=pd.read_csv(B/f'{g}_{k}_{h}'/'scores.csv') if h<9 else None
    for rate in [0,1,5,10,20,30,50]:
        for rep in range(2 if rate else 1):
            seed=3810000+100000*(1+h)+1000*j+100*rep+rate
            b=noisy(a,m,rate,seed);digest=hash_array(b)
            if prior is not None:assert set(prior[prior.seed==seed]['hash'])=={digest}
            for mode in ('auto','raw'):
                f=p/f'{mode}_{rate}_{rep}.csv'
                if rate and f.exists():
                    rows.extend(pd.read_csv(f).to_dict('records'));continue
                st=filtered(b,m,mode)
                pred=predict(st,m)
                batch=[]
                if h>=9 and 'Modular' not in pred and name=='edt':pred['Modular']=run0(st,m,mode='raw')['measured']
                for method,l in pred.items():
                    if rate==0:
                        ref=gt if h>=0 else l
                        refs[mode,method]=ref,measure(ref,m.dx)
                    ref,orig=refs[mode,method]
                    meta=dict(key=k,scene=h,group=g,method=method,rate=rate,rep=rep,mode=mode,seed=seed,hash=digest,input_db=db(a,b,m),db=db(a,st,m),mask_hash=hash_array(l))
                    r=compare_one(ref,l,orig,measure(l,m.dx),core.surface(l>0),core.surface(ref>0),m,meta,[])[0]
                    r.update(intersection=np.sum((ref>0)&(l>0)),union=np.sum((ref>0)|(l>0)))
                    batch.append(r)
                if rate in (0,10,50) and not rep and mode=='auto':
                    np.savez_compressed(f.with_suffix('.npz'),**pred)
                    if h<9:
                        old=np.load(B/f'{g}_{k}_{h}'/f'auto_{rate}.npz')['Modular']
                        pred={'Modular':old,**pred}
                    png(f.with_suffix('.png'),np.hstack([overlay(st[len(st)//2],l,gt) for l in pred.values()]))
                pd.DataFrame(batch).to_csv(f,index=False);rows+=batch
    pd.DataFrame(rows).to_csv(p/'scores.csv',index=False)
    print(p.name,flush=True)
def deterministic(st,m):return {'EDT':stable(st,m,mode='raw')['measured']}
def worker(job):measure_run('edt',job,deterministic)
if __name__=='__main__':
    import sys
    lock=S/'distance.json'
    obj={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in [Path(__file__),Path('src/mod_model.py'),Path('src/repair_model.py')]}
    if not lock.exists():lock.write_text(json.dumps(obj))
    assert json.loads(lock.read_text())==obj
    jobs=[(j,-1) for j in [0,1,4,2,3]] if sys.argv[1]=='native' else [(j,h) for h in range(9) for j in range(5)]
    with ProcessPoolExecutor(2) as pool:list(pool.map(worker,jobs))
