import sys
sys.path.insert(0,'src')
from science import *
from final_tables import summarize
import final_hold as sim

def experiment(job):
    j,native=job
    k=fields[j]['key'];m=cat[k];tag=('native_' if native else 'generated_')+k
    dst=S/(tag+'.csv')
    if dst.exists():return
    x=y=0
    if native:
        z=[0,0,52,82,140][j]
        t=pd.read_csv(M/f'{k}_{z}'/'objects0.csv').sort_values('area')
        obj=t.iloc[len(t)//2]
        x=int(np.clip(obj.x_px-160,0,m.X-320));y=int(np.clip(obj.y_px-160,0,m.Y-320))
        st=stack(m,z)[:,y:y+320,x:x+320].copy()
    else:
        orig=sim.policy['seed']
        try:
            sim.policy['seed']=273815
            st,gt,partial,exterior,shapes,z=sim.simulate(j,1)
        finally:sim.policy['seed']=orig
    rows=[];refs={};save=dict(st=st)
    if not native:save['truth']=gt
    for rate in [0,1,5,10,20,30,50]:
        seed=163411+1000*int(native)+100*j+rate
        a=noisy(st,m,rate,seed)
        for mode in ['auto','median','raw']:
            b=filtered(a,m,mode)
            d=detect2d(b,m,'raw')
            base=run0(b,m,mode='raw') if d['recovered_pixels'] else d
            ml=learned_view(d,m)
            for name,res in [('Modular',base),('Supported',d),('Logistic',ml)]:
                pred=res['measured']
                if mode=='auto' and rate==0:
                    refs[name]=pred if native else gt
                    save[name]=pred
                    if name=='Logistic':save['scores']=ml['probability']
                ref=refs[name]
                h=dict(method=name,native=native,key=k,z=z,x=x,y=y,rate=rate,mode=mode,seed=seed,
                    input_db=db(st,a,m),db=db(st,b,m),filled_pixels=d['recovered_pixels'] if name!='Modular' else 0)
                row,_,_=compare_one(ref,pred,measure(ref,m.dx),measure(pred,m.dx),core.surface(pred>0),core.surface(ref>0),m,h,[])
                rows.append(row)
    np.savez_compressed(S/(tag+'.npz'),**save)
    pd.DataFrame(rows).to_csv(dst,index=False)
    print(tag,flush=True)

if __name__=='__main__':
    freeze()
    rec={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path('studio/science.py'),S/'logistic.json',Path(__file__)]}
    f=S/'freeze.json'
    if not f.exists():f.write_text(json.dumps(rec))
    assert json.loads(f.read_text())==rec
    jobs=[(j,n) for j in range(5) for n in [False,True]]
    with ProcessPoolExecutor(2) as pool:list(pool.map(experiment,jobs))
    d=pd.concat([pd.read_csv(x) for p in ['generated_*csv','native_*csv'] for x in S.glob(p)])
    assert len(d)==630
    d.to_csv(S/'trials.csv',index=False)
    g=summarize(d,['native','method','mode','rate'])
    g.to_csv(S/'summary.csv',index=False)
    print(g.query("mode=='auto' and rate in [0,5,10]")[['native','method','rate','precision','recall','f1','iou','err_count']].round(3))
