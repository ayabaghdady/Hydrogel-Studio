"""Axial connectivity, marker stability and calibration-only endpoint check."""
from native_fields import *
def endpoint():
    m=cat[3];c=choices()[m.key];p=params[m.key]
    a,_=field(m,0);tar=evidence(a,p)
    rows=[]
    for f in [1.6,1.8,2,2.4,3,4]:
        w=apply(a,p,c,factor=f)['wall']
        v=apply(a*np.linspace(.75,1.25,len(a),dtype='f'),p,c,factor=f)['wall']
        rows.append(dict(factor=f,score=max(quality(w,tar,p),0)*dice(w,v),wall_pct=100*w.mean()))
    print(write('endpoint',rows))
def vols():
    rows=[]
    for m in cat[2:]:
        p=params[m.key];c=choices()[m.key]
        for i in [1,2]:
            a,loc=field(m,i,224,13)
            for method in methods:
                for mode in ['transfer','native']:
                    r=apply(a,p,c,method) if mode=='native' else segment(a,p,method,factor=1.6)
                    net=r['network']
                    top=nd.binary_propagation(np.broadcast_to((np.arange(len(a))==0)[:,None,None],net.shape)&net,mask=net)
                    rows.append(dict(**loc,method=method,mode=mode,dz=m.dz,dx=m.dx,z_per_width=p['width_um']/m.dz,
                        top_bottom=bool(top[-1].any()),cc26=nd.label(net,np.ones((3,3,3)))[1],
                        closed_um3=r['region'].sum()*m.dx**2*m.dz,**inspect(r,p)))
                    if mode=='native':
                        np.savez_compressed(N/f'{m.key}_{i}_{method}_3d.npz',**{k:r[k] for k in ['wall','region','partial','network','labels','uncertain','accessible']})
        write('volumes',rows);print(m.key)
    mark('volume_done',[N/'volumes.csv',*N.glob('*_3d.npz')])
def necks():
    rows=[]
    for m in cat:
        p=params[m.key];sp=(m.dx,m.dx);s=p['sigma']
        for i in [1,2]:
            with np.load(N/f'{m.key}_{i}_Watershed.npz') as f:reg=f['region']
            if not reg.any():continue
            dist=e.distance(reg,sp)
            for k in [1,2,4]:
                for n in [.5,1,2,4]:
                    b,seeds=e.bodies(reg,dist,sp,s,True,n,k)
                    assert np.array_equal(b>0,reg)
                    rows.append(dict(key=m.key,field=i,marker_um=max(m.dx,k*s),saddle_um=n*s,components=nd.label(reg)[1],seeds=seeds,ids=b.max()))
    if rows:write('markers',rows)
if __name__=='__main__':endpoint();necks();vols()
