from mod_native import *
from final_tables import summarize
def bench(job):
    j,i=job;k=fields[j]['key'];m=cat[k];tag=f'{k}_{i}'
    with np.load(F/'holdout'/tag/'truth.npz') as data:
        st=data['st'];gt=data['labels'];shape=data['shapes']
    rows=[];hit=[];ref=measure(gt,m.dx)
    for r in [0,5,10]:
        for rep in range(3 if r else 1):
            b=noisy(st,m,r,policy['seed']+10000+j*1000+i*100+rep*10+rates.index(r))
            d=run0(b,m)
            for name,l in [*baselines(b,m),('region',d['region']),('instances',d['instances']),('measured',d['measured'])]:
                meta=dict(case=tag,key=k,method=name,rate=r,rep=rep,input_db=db(st,b,m),db=db(st,b,m))
                row,_,pairs=compare_one(gt,l,ref,measure(l,m.dx),core.surface(l>0),core.surface(gt>0),m,meta,[])
                rows.append(row)
                for ii,typ in enumerate(shape,1):hit.append(dict(**meta,shape=typ,id=ii,hit=ii in dict(pairs)))
    return rows,hit
if __name__=='__main__':
    freeze()
    with ProcessPoolExecutor(3) as pool:a=list(pool.map(bench,[(j,i) for j in range(5) for i in range(3)]))
    rows=pd.DataFrame(sum([x[0] for x in a],[]));hits=pd.DataFrame(sum([x[1] for x in a],[]))
    rows.to_csv(M/'synthetic_trials.csv',index=False)
    hits.groupby(['rate','method','shape']).hit.agg(['mean','size']).to_csv(M/'shapes.csv')
    g=summarize(rows,['rate','method']);g.to_csv(M/'synthetic.csv',index=False)
    print(g[['rate','method','tp','fp','fn','precision','recall','f1','iou','splits','merges','err_count','err_total_area']].round(3).to_string(index=False))
