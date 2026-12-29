from studio.targeted import *
import studio.paired_refine as bench
from mod_native import metric
from concurrent.futures import ProcessPoolExecutor
def adapter(st,m):
    return trial(st,m)[0],None,None,None,None
def case(job):
    bench.analyze=adapter
    bench.Q=T
    a,b=bench.evaluate(job)
    pd.DataFrame(a).to_csv(T/f'pair{int(job[1])}_{job[0]}.csv',index=False)
    print(job,flush=True)
def full(job):
    k,z=job
    m=cat[k];st=stack(m,z);rows=[]
    for seed in [0,202000,202001]:
        b=filtered(noisy(st,m,10,seed) if seed else st,m,'auto')
        p,h=trial(b,m)
        if not seed:
            ref=p
            np.savez_compressed(T/f'{k}_{z}.npz',raw=st[len(st)//2],**p)
            if h:pd.DataFrame(h).to_csv(T/f'{k}_{z}.csv',index=False)
        for name,l in p.items():
            rows.append(dict(key=k,z=z,seed=seed,method=name,**metric(ref[name],l,m.dx)))
    pd.DataFrame(rows).to_csv(T/f'full{k}_{z}.csv',index=False)
    print(k,z,flush=True)
if __name__=='__main__':
    (T/'rule.sha256').write_text(hashlib.sha256(Path('studio/targeted.py').read_bytes()).hexdigest())
    with ProcessPoolExecutor(2) as pool:
        list(pool.map(full,[(fields[j]['key'],z) for j,z in [(1,0),(4,359),(0,0),(4,245)]]))
        list(pool.map(case,[(j,n) for j in (0,1,4) for n in (False,True)]))
