"""Paired full field verification and analytical contour controls."""
from studio.refinement import *
from mod_native import metric
def task(k,z):
    refs={};rows=[];m=cat[k];st=stack(m,z)
    frozen=pd.read_csv(D/'full_probe.csv')
    for seed in [0,202000,202001]:
        b=filtered(noisy(st,m,10,seed) if seed else st,m,'auto')
        preds,*_=analyze(b,m)
        for name,l in preds.items():
            if seed==0:refs[name]=l
            r=metric(refs[name],l,m.dx)
            if name=='Modular':
                f=frozen[(frozen.key==k)&(frozen.method==name)&(frozen.seed==seed)].iloc[0]
                assert all(np.isclose(f[j],r[j],equal_nan=True) for j in ('count','ref','f1','iou','err_count'))
            rows.append(dict(key=k,z=z,seed=seed,method=name,**r))
    print(k,flush=True);return rows
if __name__=='__main__':
    y,x=np.indices((250,250));u=((x-125)/60)**2+((y-125)/32)**2<=1
    t,loops=morphology(u.astype('i'),1)
    h,_=morphology((u&((x-125)**2+(y-125)**2>25)).astype('i'),1)
    assert t.area[0]==u.sum() and h.area[0]==u.sum()-81 and h.perimeter[0]>t.perimeter[0]
    assert abs(t.a[0]-60)<.5 and abs(t.b[0]-32)<.5 and h.loops[0]==2
    pd.concat([t,h]).to_csv(Q/'ellipse_control.csv',index=False)
    with ProcessPoolExecutor(2) as pool:
        out=pd.DataFrame(sum(pool.map(task,cat,[0,0,124,104,245]),[]))
    out.to_csv(Q/'full_check.csv',index=False)
    print(out[out.seed>0].groupby('method')[['iou','f1','err_count','err_occupancy']].mean())
