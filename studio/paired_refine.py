from studio.refinement import *
import final_hold as sim
from eval_metrics import assign,boundary
from concurrent.futures import ProcessPoolExecutor
def evaluate(job):
    j,native=job;k=fields[j]['key'];m=cat[k];z=[0,0,112,82,217][j]
    sim.policy['seed']=541490
    if not native:a,gt,*_=sim.simulate(j,1)
    else:
        a=stack(m,z)
        objs=pd.read_csv(M/f'{k}_{z}'/'objects0.csv').sort_values('area')
        r=objs.iloc[len(objs)//2]
        x=int(np.clip(r.x_px-256,0,m.X-512));y=int(np.clip(r.y_px-256,0,m.Y-512))
        a=a[:,y:y+512,x:x+512].copy()
    rows=[];details=[];refs={}
    for rate in [0,1,5,10,20,30,50]:
        for rep in range(2 if rate else 1):
            seed=671000+100*j+rate+1000*rep
            b=noisy(a,m,rate,seed)
            for mode in ('auto','raw'):
                st=filtered(b,m,mode)
                preds,_,_,_,_=analyze(st,m)
                for name,l in preds.items():
                    if not rate:refs[mode,name]=l if native else gt
                    ref=refs[mode,name]
                    h=dict(key=k,native=native,method=name,rate=rate,mode=mode,rep=rep,seed=seed,input_db=db(a,b,m),db=db(a,st,m))
                    orig=measure(ref,m.dx);now=measure(l,m.dx)
                    u=core.surface(ref>0);v=core.surface(l>0)
                    row,detail,pairs=compare_one(ref,l,orig,now,v,u,m,h,[])
                    if name=='Modular':base=set(i for i,_ in pairs);fp=row['fp']
                    if not native:
                        row.update(gained=len(set(i for i,_ in pairs)-base),lost=len(base-set(i for i,_ in pairs)),delta_fp=row['fp']-fp)
                    for n in (1,2,3):row[f'bf{n}px']=boundary(u,v,m.dx,n*m.dx)[2] if u.any() or v.any() else np.nan
                    row.update(tol_um=params[k]['sigma'],dx=m.dx,holes=ndi.label(ndi.binary_fill_holes(l>0)&(l==0))[1])
                    rows.append(row);details.extend(detail)
                if rate==0 and mode=='auto':
                    np.savez_compressed(Q/f'case_{native}_{k}.npz',raw=a[len(a)//2],**preds,**({} if native else dict(truth=gt)))
    return rows,details
if __name__=='__main__':
    f=Q/'frozen.json'
    lock={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path('studio/refinement.py'),Path(__file__)]}
    if not f.exists():f.write_text(json.dumps(lock))
    assert json.loads(f.read_text())==lock
    with ProcessPoolExecutor(2) as pool:r=list(pool.map(evaluate,[(j,n) for n in (False,True) for j in range(5)]))
    for i,name in enumerate(['metrics','matches']):
        d=pd.DataFrame(sum([p[i] for p in r],[]));d.to_csv(Q/f'{name}.csv',index=False)
        print(name,len(d))
