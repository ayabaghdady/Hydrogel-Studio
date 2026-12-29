from final_full import *
def stress_one(job):
    j,i=job;m=cat[fields[j]['key']]
    syn=i<0
    dest=F/'stress';dest.mkdir(exist_ok=True)
    tag=directory(job).name if not syn else f'{m.key}_{-i-1}'
    if (dest/(tag+'.csv')).exists():return
    if syn:
        with np.load(F/'holdout'/tag/'truth.npz') as data:st=data['st'];gt=data['labels'];z=-1
    else:
        st,m,meta0=case(job);z=meta0['z']
        with np.load(directory(job)/'case.npz') as data:assert np.array_equal(data['native'],st)
    rows=[];detail=[]
    def add(ref,l,kind,rate,mode,rep,ps0,ps,domain):
        h=dict(case=tag,key=m.key,z=z,kind=kind,method=selected(),mode=mode,rate=rate,rep=rep,input_db=ps0,db=ps,reference=domain)
        d,pairs,_=compare_one(ref,l,measure(ref,m.dx),measure(l,m.dx),core.surface(l>0),core.surface(ref>0),m,h,[])
        rows.append(d);detail.extend(pairs)
    base=prediction(st,m)
    if not syn:
        np.savez_compressed(dest/(tag+'.npz'),labels=base)
        for r in rates:
            for rep in range(3 if r else 1):
                b=noisy(st,m,r,8100000+1000*j+100*i+rep*10+rates.index(r))
                for mode in ['raw','median','auto']:
                    a=np.stack([clean(v,m,mode) for v in b])
                    l=prediction(b,m,mode)
                    add(base,l,'impulse',r,mode,rep,db(st,b,m),db(st,a,m),'native_stability')
    for kind,b,_,s in stress(st,m):
        if kind in ('low','high','median1'):continue
        l=prediction(b,m,scale=s)
        for domain,ref in ([('synthetic_truth',gt),('synthetic_stability',base)] if syn else [('native_stability',base)]):
            a,c=align(ref,l,kind)
            add(a,c,kind,0,'auto',0,np.nan,np.nan,domain)
    pd.DataFrame(detail).to_csv(dest/(tag+'_matches.csv'),index=False)
    pd.DataFrame(rows).to_csv(dest/(tag+'.csv'),index=False);print(tag,flush=True)
if __name__=='__main__':
    freeze_rules()
    with ProcessPoolExecutor(2) as pool:list(pool.map(stress_one,jobs2))
    t=pd.concat([pd.read_csv(f) for f in (F/'stress').glob('*.csv') if '_matches' not in f.name])
    assert len(t)==11*62+15*10
    t.to_csv(F/'stress.csv',index=False)
