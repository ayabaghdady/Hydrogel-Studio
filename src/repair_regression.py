"""Only cached, known holdout and real fields. Same paired draws as frozen evaluation."""
from repair_fields import *
from final_tables import summarize
def trial(job):
    j,i=job;m=cat[fields[j]['key']]
    syn=i<0
    if syn:
        ii=-i-1;tag=f'{m.key}_{ii}'
        with np.load(F/'holdout'/tag/'truth.npz') as data:st=data['st'];ref=data['labels']
    else:
        tag=directory(job).name;st,m,meta0=case(job)
        ref=repaired(st,m)['l']
    orig=measure(ref,m.dx)
    rows=[]
    for r in rates:
        for rep in range(3 if r else 1):
            seed0=policy['seed']+10000+j*1000+ii*100+rep*10+rates.index(r) if syn else 8100000+1000*j+100*i+rep*10+rates.index(r)
            b=noisy(st,m,r,seed0)
            for mode in ['raw','median','auto']:
                a=np.stack([denoise(v,m,mode,1) for v in b])
                d=repaired(b,m,mode);l=d['l']
                h=dict(case=tag,key=m.key,method='Repair',reference='truth' if syn else 'native_stability',mode=mode,rate=r,rep=rep,input_db=db(st,b,m),db=db(st,a,m),changed=d['rec']['changed'])
                row,_,_=compare_one(ref,l,orig,measure(l,m.dx),core.surface(l>0),core.surface(ref>0),m,h,[])
                rows.append(row)
    print(tag,flush=True)
    return rows
if __name__=='__main__':
    lock()
    with ProcessPoolExecutor(4) as pool:t=pd.DataFrame(sum(pool.map(trial,jobs2),[]))
    t.to_csv(B0/'regression.csv',index=False)
    frozen=pd.concat([pd.read_csv(F/'holdout.csv').query("method=='Adaptive'"),pd.read_csv(F/'stress.csv').query("kind=='impulse'")])
    pair=t.merge(frozen,on=['case','mode','rate','rep','reference'],validate='one_to_one',suffixes=('','_old'))
    assert len(pair)==26*57
    np.testing.assert_allclose(pair.input_db,pair.input_db_old)
    d=pd.concat([t,frozen])
    stats=summarize(d,['reference','method','mode','rate'])
    stats.to_csv(B0/'robustness.csv',index=False)
    summarize(d,['reference','method','key','mode','rate']).to_csv(B0/'channels.csv',index=False)
    print(stats.query("mode=='auto' and rate in [0,10,50]")[['reference','method','rate','precision','recall','f1','iou','err_count','err_total_area']].round(3).to_string(index=False))
