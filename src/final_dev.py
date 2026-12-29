from final_model import *
def assess(gt,l,m,meta):
    a=measure(gt,m.dx);b=measure(l,m.dx)
    r,pairs,_=compare_one(gt,l,a,b,core.surface(l>0),core.surface(gt>0),m,meta,[])
    return r
def one(job):
    path=directory(job);m=cat[fields[job[0]]['key']]
    with np.load(path/'case.npz') as data:
        gt=data['truth'];st=data['native'];seed=int(data['seed'])
    rows=[]
    for rate in [0,10]:
        rng=np.random.default_rng(seed*100+rate);a=st.copy()
        for v in a:
            idx=rng.choice(v.size,round(v.size*rate/100),replace=False);v.flat[idx]=rng.integers(2,size=len(idx))*m.peak
        for stage,mode,name in [(0,'raw','Regions'),(1,'raw','Markers'),(2,'raw','Edges'),(3,'raw','Verified'),(3,'auto','Adaptive'),(3,'median','Median')]:
            l=prediction(a,m,mode,stage)
            rows.append(assess(gt,l,m,dict(case=path.name,method=name,rate=rate)))
    return rows
if __name__=='__main__':
    with ProcessPoolExecutor(4) as pool:d=pd.DataFrame(sum(pool.map(one,[j for j in jobs2 if j[1]<0]),[]))
    d.to_csv(F/'ablation.csv',index=False)
    g=d.groupby(['rate','method']);t=g[['tp','fp','fn','splits','merges']].sum()
    t['F1']=2*t.tp/(2*t.tp+t.fp+t.fn)
    t=t.join(g[['iou','err_total_area','err_count','err_mean_a','err_mean_b']].mean())
    print(t.round(3).to_string());t.to_csv(F/'dev.csv')
