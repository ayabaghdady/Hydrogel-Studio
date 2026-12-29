from mod_native import *
def verify(job):
    k,z=job;m=cat[k];p=M/f'{k}_{z}'
    for _ in range(600):
        if (p/'scores.csv').exists():break
        time.sleep(2)
    s=pd.read_csv(p/'scores.csv')
    s=s[s.method=='measured']
    t=pd.read_csv(p/'transforms.csv')
    e=t[t.ref>0]
    def passing(r):
        return (r.iou>=G['iou'])&(r.err_count<=G['count'])&(r.err_occupancy<=G['area'])&(r.ref>0)
    pick=s[s.rate==0].iloc[0]
    rows=[]
    for r in [0,1,5,10]:
        with np.load(p/f'labels{r}.npz') as q:
            a=q['region'];l=q['instances'];b=q['measured'];v=q['state'];n=q['lengths'].astype(int);pts=q['points']
            assert np.array_equal(a>0,l>0) and np.array_equal(b>0,v==1)
            assert np.array_equal(l>0,(v==1)|(v==2)) and np.array_equal(l[v==1],b[v==1])
            assert n.sum()==len(pts)
            assert np.isfinite(pts).all() and np.array_equal(pts[np.cumsum(n)-n],pts[np.cumsum(n)-1])
            assert np.array_equal(np.unique(pts[:,0]),np.unique(b)[1:])
            if b.any():
                obs=pd.read_csv(p/f'objects{r}.csv')
                assert np.isfinite(obs[['x_um','y_um','a','b','area','perimeter','radial_rms']]).all().all()
                assert obs.px.min()>1 and (obs.a>=obs.b).all() and (obs.b>0).all()
                assert np.isclose(obs.area.sum(),(b>0).sum()*m.dx*m.dy)
                assert np.array_equal(obs.px,np.bincount(b.ravel())[obs.id])
            rows.append(dict(key=k,z=z,rate=r,open=(v==3).mean(),unresolved=(v==2).mean(),retained=(v==1).mean(),holes=nd.label(nd.binary_fill_holes(a>0)&(a==0))[1]))
            if r==0:body=b>0
    # Retain exactly the prior native multiscale reference, no substitute count target.
    oldd=repaired(stack(m,z),m,debug=True)
    ev=oldd['ev'];cc=oldd['trace'][2];dx,_,rad=sampling(m)
    valid=maxima(cc,core_distance(cc>0,dx),int(cc.max())+1)>=rad
    support=np.isin(cc,ev.parent[ev.persistence>.5])&valid[cc]
    assert support.sum()==oldd['rec']['supported_pixels']
    retained=body[support].mean() if support.any() else np.nan
    gates=dict(calibration=np.isclose(m.dx,m.dy) and dx>0,geometry=True,no_single=True,nonempty=pick['count']>0,occupancy=pick.occupancy<=G['max_occupancy'],fragmentation=pick['count']<=pick.parents*(1+G['count']),retention=retained>=1-G['area'],stability=passing(s[s.rate==1]).all() and passing(e).all())
    if z==217:
        top=cc==np.bincount(cc.ravel())[1:].argmax()+1
        gates['retention'] &= body[top].mean()>=1-G['area']
    oldpass=all(gates.values())
    gates['noise5_10']=passing(s[s.rate>=5]).all()
    return dict(key=k,z=z,**gates,prior_gate=oldpass,passed=all(gates.values()),crop_tests=len(e),retained_fraction=retained,failures=' '.join(e.kind[~passing(e)].tolist()+['noise'+str(x) for x in s.rate[~passing(s)]])),rows
def main():
    freeze()
    with ProcessPoolExecutor(2) as pool:r=list(pool.map(verify,native_jobs))
    g=pd.DataFrame([x[0] for x in r]);g.to_csv(M/'gates.csv',index=False)
    pd.DataFrame(sum([x[1] for x in r],[])).to_csv(M/'qc.csv',index=False)
    print(g[['key','z','prior_gate','passed','retained_fraction','failures']].to_string(index=False))
    scores=pd.concat([pd.read_csv(M/f'{k}_{z}'/'scores.csv') for k,z in native_jobs])
    main=scores[~scores.method.isin(['filter','peaks'])]
    assert len(main)==352
    q=main.groupby(['method','rate'])
    out=q[['precision','recall','f1','iou','err_count','err_density','err_occupancy']].mean().join(q[['split','merge','count']].sum())
    out.to_csv(M/'native.csv')
    print(out.xs(5,level='rate').round(3).to_string())
    scores[scores.apply(lambda v:(v.key,v.z) in focus,axis=1)&scores.method.isin(['Repair','filter','peaks','measured'])].to_csv(M/'ablation.csv',index=False)
    (M/'decision.json').write_text(json.dumps(dict(gate='PASS' if g.passed.all() else 'STOP',original_pass=int(g.prior_gate.sum()),expanded_pass=int(g.passed.sum()),bulk=False)))
if __name__=='__main__':main()
