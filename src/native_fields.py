"""Paired material constraints, edge-only barriers and network diagnostics."""
from native_adapt import *
def network(w,p):
    sp=(p['dx'],)*2 if w.ndim==2 else (p['dz'],p['dx'],p['dx'])
    c,n=nd.label(~w)
    lateral=e.frame_ids(c,range(c.ndim-2,c.ndim))
    border=e.frame_ids(c,range(c.ndim))
    enclosed=(c>0)&~np.isin(c,border)
    partial=(c>0)&np.isin(c,border)&~np.isin(c,lateral)
    radii=nd.maximum(e.distance(enclosed,sp),c,np.arange(1,n+1)) if enclosed.any() else np.array([])
    return dict(raw_closed=nd.label(enclosed)[1],axial=nd.label(partial)[1],max_radius=max(radii,default=0),
        lateral_pct=100*((c>0)&np.isin(c,lateral)).mean(),network_cc=n)
def inspect(r,p):
    return dict(**network(r['wall'],p),wall_pct=r['wall'].mean()*100,threshold=r['cut'],edge_pct=100*r['edge'].mean(),
        uncertain_pct=100*r['uncertain'].mean(),occupancy_pct=100*r['region'].mean(),accepted=nd.label(r['region'])[1],
        partial=nd.label(r['partial'])[1],ids=r['labels'].max())
def legacy():
    rows=[]
    for m in cat:
        p=params[m.key]
        for j in [1,2]:
            a,loc=sample(m,j)
            for method in methods:
                if j==1:
                    with np.load(R/f'{m.key}_{method}_V4.npz') as z:w=z['wall'];reg=z['region']
                else:
                    r=segment(a,p,method,factor=1.6);w=r['wall'];reg=r['region']
                rows.append(dict(**loc,method=method,guard_um=p['width_um'],wall_pct=100*w.mean(),accepted=nd.label(reg)[1],**network(w,p)))
    df=write('legacy',rows)
    assert (df.accepted==0).sum()==36
    mark('legacy_done',[N/'legacy.csv'])
def fields():
    oldrows=[];rows=[];sweep=[];abl=[]
    for m in cat:
        key=m.key;p=params[key];c=choices()[key]
        for i in [0,1,2]:
            a,loc=field(m,i)
            oldrows.append(dict(**loc,**profile(a,p)))
            if i==0:continue
            base=apply(a,p,c)
            t=evidence(a,p)
            for factor in [.6,.8,1,1.2,1.4,1.6,.95*c['factor'],1.05*c['factor']]:
                u=apply(a,p,c,factor=factor)
                sweep.append(dict(**loc,factor=factor,transition_corr=quality(u['wall'],t,p),**inspect(u,p)))
            for method in methods:
                r=base if method=='Otsu' else apply(a,p,c,method)
                assert not r['added'].any()
                oldr=segment(a,p,method,factor=1.6)
                for name,obj in [('transfer',oldr),('native',r)]:
                    rows.append(dict(**loc,method=method,model=name,transition_corr=quality(obj['wall'],t,p),**inspect(obj,p)))
                for name,obj in [('shared',r),('weak_support',apply(a,p,c,method,localize=False))]:
                    abl.append(dict(**loc,method=method,mode=name,wall_dice=dice(obj['wall'],base['wall']),
                        edge_dice=dice(obj['edge'],base['edge']),region_dice=dice(obj['region'],base['region']),
                        changed_pixels=(obj['wall']!=base['wall']).sum(),**inspect(obj,p)))
                if method in methods[:2]:
                    abl.append(dict(**loc,method=method,mode='edge_only',**network(r['edge'],p)))
                np.savez_compressed(N/f'{key}_{i}_{method}.npz',**{k:r[k] for k in ['wall','region','network','accessible','uncertain','labels','edge']},transfer=oldr['wall'])
        for name,tab in [('fields',rows),('statistics',oldrows),('ablation',abl),('sweep',sweep)]:write(name,tab)
        mark(key+'_fields',list(N.glob(key+'_*_*.npz')))
        print(key)
    mark('fields_done',[N/(k+'.csv') for k in ['fields','statistics','ablation','sweep']])
if __name__=='__main__':legacy();fields()
