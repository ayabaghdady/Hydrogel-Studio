"""Predeclared native 10% gate recheck with full image context."""
from studio.production import *
from mod_native import metric
def task(key):
    k,z=key;m=cat[k];refs={};rows=[]
    st=np.stack([np.load(paths(k)/f'in{z+j}.npz')['raw'] for j in ([-1,0,1] if m.Z>1 else [0])])
    for seed in [0,202000,202001]:
        check()
        a=noisy(st,m,10,seed) if seed else st
        b=filtered(a,m,'auto')
        d=run0(b,m,mode='raw')
        for name,pred in [('Modular',d),('Local',correction(b,m,d,False))]:
            l=pred['measured']
            if not seed:
                refs[name]=l
                if name=='Modular' and (paths(k)/f'section{z}.npz').exists():
                    with np.load(paths(k)/f'section{z}.npz') as f:assert np.array_equal(unpack(f,'instances')*(unpack(f,'state')==1),l)
            rows.append(dict(key=k,z=z,seed=seed,method=name,rate=10 if seed else 0,input_db=db(st,a,m),db=db(st,b,m),**metric(refs[name],l,m.dx)))
    print(k,flush=True)
    return rows
if __name__=='__main__':
    jobs=list(zip(cat,[0,0,124,104,245]))
    with ThreadPoolExecutor(2) as pool:a=pd.DataFrame(sum(pool.map(task,jobs),[]))
    a.to_csv(D/'full_probe.csv',index=False)
    print(a.groupby(['method','rate']).agg({'f1':'mean','iou':'mean','err_count':'mean','count':'sum'}))
