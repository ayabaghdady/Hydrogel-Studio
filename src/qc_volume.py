"""Cross-spacing controls, nominal shape benchmark and matched native slabs."""
from qc_native import *

def synthetic3(shape,p):
    """Fixed physical shape across stacks. Analytic sampling avoids upsampling acquired data."""
    step=p['dx']; dz=p['dz']
    size=128 if step>.2 else 256
    h=int(np.ceil(9/dz))
    z,y,x=np.ogrid[-h:h+1,:size,:size]
    u=(x-(size-1)/2)*step
    w=(y-(size-1)/2)*step
    t=z*dz
    if shape in ('circle','ellipse','elongated'):
        rx,ry={'circle':(8,8),'ellipse':(11,6),'elongated':(13,3)}[shape]
        mask=(u/rx)**2+(w/ry)**2+(t/6)**2<=1
    elif shape=='irregular':
        mask=u*u+w*w+(1.35*t)**2<= (8+1.5*np.sin(5*np.arctan2(w,u)))**2
    else:
        sep=5.8 if shape=='touching' else 8
        mask=(np.abs(u)-sep)**2+w*w+t*t<=6**2
        if shape=='connected':mask |= (abs(u)<8)&(w*w+t*t<=1.55**2)
    truth=mask.astype('uint16')
    if shape in ('touching','connected'):truth+=((u>0)&mask).astype('uint16')
    sp=(dz,step,step)
    dist=nd.distance_transform_edt(~mask,sampling=sp)
    wall=(dist>0)&(dist<=1.45)
    a=nd.gaussian_filter(wall.astype('f'),[.39/s for s in sp])
    # Deliberately keep the artificial signal and noise fixed across grids.
    a=950+21000*a+np.random.default_rng(42).normal(0,230,a.shape)
    return np.clip(np.rint(a),0,65535).astype('uint16'),truth,sp

def check_synth(m,p):
    f=Q/m.key/'synthetic3.csv'
    if f.exists():return
    rows=[]
    for shape in shapes:
        a,t,sp=synthetic3(shape,p)
        b=prepare(a,p,'bilateral')
        for method in methods:
            r=run(b,p,method)
            g=validate(r,t,sp)
            rows.append(dict(key=m.key,shape=shape,method=method,ref=digest(t),input_hash=digest(b),
              dz=m.dz,dx=m.dx,planes=len(a),false_ids=g['instances']-g['matched'],missed=g['true_instances']-g['matched'],
              true_um3=np.prod(sp)*np.count_nonzero(t),pred_um3=np.prod(sp)*r['region'].sum(),**g))
            del r
        print(m.key,shape,rss(),flush=True)
    write(pd.DataFrame(rows),f)

def real3(m,p):
    f=Q/m.key/'native3.csv'
    if f.exists():return
    rows=[]
    for j in [1,2]:
        a,loc=sample(m,j,C['volume_side'],C['slab'])
        b=prepare(a,p,'bilateral')
        data={'native':a}
        for method in methods:
            for name,kw in [('nominal',{}),('low',dict(factor=.95)),('high',dict(factor=1.05))]+([('26links',dict(axial=False))] if method=='Canny' else []):
                r=run(b,p,method,**kw)
                voxel=m.dz*m.dx*m.dy
                if name=='nominal':
                    data[method+'_wall']=r['wall'];data[method+'_uncertain']=r['uncertain']
                    data[method+'_labels']=r['labels'];data[method+'_partial']=r['partial']
                rows.append(dict(**loc,method=method,case=name,voxel_um3=voxel,sigma_z=p['sigma']/m.dz,
                   wall_pct=r['wall'].mean()*100,network_cc=r['components'],closed_um3=r['region'].sum()*voxel,
                   partial_um3=r['partial'].sum()*voxel,access_pct=100*r['accessible'].mean(),
                   closed_ids=np.unique(r['labels'][r['region']]).size,axial_ids=np.unique(r['labels'][r['partial']]).size))
        compressed(Q/m.key/loc['split']/'slab.npz',**data)
    write(pd.DataFrame(rows),f)

def check2():
    p=calibrate(sample(next(x for x in v.catalog().itertuples() if x.key=='C2_AF555'),0)[0],next(x for x in v.catalog().itertuples() if x.key=='C2_AF555'))
    rows=[]
    for shape in shapes:
        a,t,sp=phantom(shape,'base')
        for kind in C['filters']:
            b=prepare(a,p,kind)
            for method in methods:
                r=run(b,p,method)
                g=validate(r,t,sp); meas,_=measure(r,p['dx'],True)
                rows.append(dict(shape=shape,method=method,mode=kind,input_hash=digest(b),ref=digest(t),
                     missed=g['true_instances']-g['matched'],false_ids=g['instances']-g['matched'],**g,**meas))
    write(pd.DataFrame(rows),Q/'synthetic2.csv')
if __name__=='__main__':
    eng.TRANSVERSE_PHYSICAL=False  # baseline comparison; qc_physical.py runs the physical variant
    check2()
    for m in v.catalog().itertuples():
        if m.Z>1:
            p=calibrate(sample(m,0)[0],m)
            real3(m,p)
            check_synth(m,p)

