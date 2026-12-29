import sys
sys.path.insert(0,'src')
from science import *
from mod_native import metric

def test(job):
    k,z=job
    m=cat[k];st=stack(m,z)
    rows=[];refs={}
    for rate in [0,5,10]:
        d=detect2d(nt(st,m,z,rate),m)
        with np.load(M/f'{k}_{z}'/f'labels{rate}.npz') as prev:base=prev['measured']
        for name,pred in [('Modular',base),('Supported',d['measured']),('Logistic',learned_view(d,m)['measured'])]:
            if rate==0:refs[name]=pred
            rows.append(dict(key=k,z=z,rate=rate,method=name,filled=d['recovered_pixels'] if name!='Modular' else 0,
                        **metric(refs[name],pred,m.dx)))
    pd.DataFrame(rows).to_csv(S/f'full_{k}_{z}.csv',index=False)
    print(k,z,flush=True)
    return rows

if __name__=='__main__':
    with ProcessPoolExecutor(2) as pool:a=list(pool.map(test,native_jobs))
    d=pd.DataFrame(sum(a,[]))
    d.to_csv(S/'full.csv',index=False)
    print(d.groupby(['method','rate']).agg({'f1':'mean','iou':'mean','count':'sum','err_count':'mean','filled':'sum'}))
