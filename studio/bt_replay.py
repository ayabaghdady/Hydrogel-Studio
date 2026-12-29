"""Paired frozen benchmark. Never tune on its results."""

from studio.bt_planar import *
from studio.bt_gate import support
from studio.qa_frozen import generate
from eval_metrics import boundary
def evaluate(job):
    j,h=job;k=list(cat)[j];m=cat[k]
    native=h<0;group='native' if native else 'regression' if h<6 else 'fresh'
    p=B/f'{group}_{k}_{h}';p.mkdir(exist_ok=True)
    if (p/'scores.csv').exists():return
    if native:a=stack(m,Z[j]);gt=None
    elif h<6:
        with np.load(A/f'sim{h}_{k}'/'truth.npz') as f:a=f['stack'];gt=f['labels'];sh=f['shapes']
    else:
        sim.policy['seed']=91374031+10000*h
        a,gt,partial,exterior,sh,z=generate(j,h%3)
        np.savez_compressed(p/'truth.npz',labels=gt,stack=a,shapes=sh)
    refs={};rows=[];cases=[]
    for rate in [0,1,5,10,20,30,50]:
        for rep in range(2 if rate else 1):
            seed=3810000+100000*(1+h)+1000*j+100*rep+rate
            b=noisy(a,m,rate,seed)
            for mode in ('auto','raw'):
                file=p/f'{mode}_{rate}_{rep}.csv'
                if rate and file.exists():
                    rows.extend(pd.read_csv(file).to_dict('records'));continue
                st=filtered(b,m,mode)
                if j<2:
                    predictions,_=predict(st,m)
                else:
                    l,d=support(st,m,prepared=True)
                    predictions=dict(Modular=d['measured'],Support=l)
                digest=hashlib.sha256(b.tobytes()).hexdigest()
                if h<6:
                    archived=A/(f'native_{k}' if native else f'sim{h}_{k}')
                    prior=pd.read_csv(archived/f'{mode}_{rate}_{rep}.csv').iloc[0]
                    assert digest==prior['hash']
                batch=[]
                for name,l in predictions.items():
                    if not rate:refs[mode,name]=l if native else gt
                    ref=refs[mode,name]
                    meta=dict(key=k,scene=h,group=group,method=name,rate=rate,rep=rep,mode=mode,seed=seed,hash=digest,input_db=db(a,b,m),db=db(a,st,m))
                    u=core.surface(ref>0);v=core.surface(l>0)
                    r,_,pairs=compare_one(ref,l,measure(ref,m.dx),measure(l,m.dx),v,u,m,meta,[])
                    r.update(intersection=np.sum((ref>0)&(l>0)),union=np.sum((ref>0)|(l>0)),tol_um=params[k]['sigma'],tol_px=params[k]['sigma']/m.dx)
                    if h<6 and name=='Modular':
                        r['archive_repeatable']=np.allclose([r[x] for x in ('tp','fp','fn','iou','boundary_f1')],[prior[x] for x in ('tp','fp','fn','iou','boundary_f1')],equal_nan=True)
                    if rate==0 and mode=='auto':
                        for n in (1,2,3):r['bf'+str(n)]=boundary(u,v,m.dx,n*m.dx)[2] if u.any() or v.any() else np.nan
                        if not native:
                            x,y,iou,frac=overlap(ref,l)
                            for i,s in enumerate(sh,1):
                                hit=x==i;part=np.sum(hit&(frac>=.1));merge=any(np.sum((y==j0)&(frac>=.1))>1 for j0 in y[hit&(frac>=.1)])
                                reason='match' if i in dict(pairs) else 'absent' if not hit.any() else 'split' if part>1 else 'merge' if merge else 'low IoU'
                                cases.append(dict(key=k,scene=h,group=group,method=name,id=i,shape=s,reason=reason,best=iou[hit].max(initial=0)))
                    batch.append(r)
                if rep==0 and (rate in [0,10,50] or native):
                    tag=f'{mode}_{rate}'
                    np.savez_compressed(p/(tag+'.npz'),**predictions)
                    png(p/(tag+'.png'),np.hstack([overlay(st[len(st)//2],l,gt) for l in predictions.values()]))
                pd.DataFrame(batch).to_csv(file,index=False);rows+=batch
    pd.DataFrame(cases).to_csv(p/'objects.csv',index=False)
    pd.DataFrame(rows).to_csv(p/'scores.csv',index=False)
    print(p.name,flush=True)
if __name__=='__main__':
    import sys
    f=B/'frozen.json'
    obj=dict(baseline='Modular',arms=['Competition','Augment','Support'],match=.5,seed=91374031,sha={s:hashlib.sha256(Path('studio/bt_'+s+'.py').read_bytes()).hexdigest() for s in ['probe','planar','gate','eval']})
    if not f.exists():f.write_text(json.dumps(obj,indent=2))
    assert json.loads(f.read_text())==obj
    (B/'replay_driver.sha256').write_text(hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    jobs=[(j,-1) for j in [0,1,4,3,2]] if sys.argv[1]=='native' else [(j,h) for h in range(9) for j in range(5)]
    with ProcessPoolExecutor(2) as pool:list(pool.map(evaluate,jobs))

