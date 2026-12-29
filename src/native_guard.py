"""Audit minimum size without promoting rejected holes to pores."""
from native_fields import *
def guards():
    rows=[];necks=[]
    for m in cat:
        p=params[m.key];s=p['sigma'];sp=(m.dx,m.dx)
        for i in [1,2]:
            a,loc=sample(m,i)
            for method in methods:
                r=apply(a,p,choices()[m.key],method)
                rows.append(dict(**loc,method=method,**inspect(r,p)))
                if i==1:
                    np.savez_compressed(N/(m.key+'_'+method+'_review.npz'),**{k:r[k] for k in ['wall','region','edge','labels','network','uncertain','accessible']})
                if method=='Watershed' and r['region'].any():
                    dist=e.distance(r['region'],sp)
                    for k,n in [(1,.5),(2,1),(3,2),(4,4)]:
                        b,seeds=e.bodies(r['region'],dist,sp,s,True,n,k)
                        necks.append(dict(**loc,marker_um=max(m.dx,k*s),neck_um=n*s,components=nd.label(r['region'])[1],seeds=seeds,ids=b.max()))
        write('original_adapted',rows)
        if necks:write('original_markers',necks)
    pts=pd.read_csv(R/'points.csv')
    for idx,t in pts.iterrows():
        a=pd.DataFrame(rows)
        loc=a[(a.key==t.key)&(a.split=='test1')].iloc[0]
        with np.load(N/(t.key+'_Otsu_review.npz')) as r:
            for k in ['wall','region','accessible','uncertain']:
                pts.loc[idx,k]=int(r[k][t.native_y-loc.y,t.native_x-loc.x])
    write('expert_crosswalk',pts)
    mark('review_done',[N/'original_adapted.csv',N/'expert_crosswalk.csv'])
def sizes():
    rows=[];tests=[]
    for m in cat:
        p=params[m.key];sp=(m.dx,m.dx);s=p['sigma']
        for i in [1,2]:
            with np.load(N/f'{m.key}_{i}_Otsu.npz') as f:w=f['wall']
            cc,n=nd.label(~w)
            inside=(cc>0)&~np.isin(cc,e.frame_ids(cc,[0,1]))
            rad=e.distance(inside,sp)
            for guard in [0,m.dx*2,s*2,p['width_um']/2,p['width_um']]:
                valid=nd.maximum(rad,cc,np.arange(n+1))>=guard
                reg=inside&valid[cc]
                rows.append(dict(key=m.key,field=i,guard_um=guard,components=nd.label(reg)[1],area_um2=reg.sum()*m.dx**2))
        # isolate instance partitions using known support on channel-specific grids
        y,x=np.mgrid[-48:49,-72:73]*m.dx
        for name in ['single','two','broad']:
            # identical doublet support with alternative instance interpretations
            r=10*s
            mask=(abs(x)-.85*r)**2+y*y<r*r
            t=mask.astype(int)*(1+(x>0).astype(int)) if name=='two' else mask.astype(int)
            if name=='single':t=((x/1.6)**2+y*y<r*r).astype(int)
            d=e.distance(t>0,sp)
            for k in [1,2,4]:
                for n in [.5,1,2,4]:
                    b,seeds=e.bodies(t>0,d,sp,s,True,n,k)
                    v=old.validate(dict(region=t>0,labels=b,boundary=e.surface(t>0)),t,sp)
                    tests.append(dict(key=m.key,shape=name,marker_um=max(k*s,m.dx),neck_um=n*s,**v))
    write('guard',rows);write('instances',tests)
    mark('guard_done',[N/'guard.csv',N/'instances.csv'])
if __name__=='__main__':sizes();guards()
