"""Additional descriptive test on six full frames. Not used to change the original gate."""
from auto_stress import *
from auto_context import enclosed
def apply(st,m,f=1.,scale=1.):
    p=params[m.key];s=p['sigma']*scale/m.dx
    w=np.exp(-.5*(m.dz/p['width_um'])**2)
    u=nd.gaussian_filter((st[1].astype('f')+w*(st[0].astype('f')+st[2]))/(1+2*w),2*s)
    med=np.median(u);cut=med+f*3*1.4826*np.median(np.abs(u-med))
    l,sizes=enclosed(u,cut)
    ok=sizes*(m.dx/scale)**2>=np.pi*(p['width_um']/2)**2;ok[0]=False
    ids=l*ok[l]
    body=ids>0
    return dict(body=body,area=body.mean(),n=np.count_nonzero(np.unique(ids)),largest_px=np.bincount(ids.ravel())[1:].max(initial=0),cut=cut,ids=ids)
def run(t):
    m=cat[t['key']];z=t['z'];name=t['name']
    st=np.stack([v.read_one(m,h) for h in range(z-1,z+2)])
    base=apply(st,m)
    if t in fields:
        assert np.array_equal(base['ids'],np.load(D/(m.key+'_signal.npz'))['k3'])
    rows=[]
    for cond,a,s,_,_ in [('clean',st,1,None,None),('factor0.9',st,1,None,None),('factor1.1',st,1,None,None),*variants(st,m,False)]:
        d=apply(a,m, float(cond[6:]) if cond.startswith('factor') else 1,s)
        if cond=='rotate':d['body']=np.rot90(d['body'],-1)
        test=compare(base,d)
        rows.append(dict(name=name,z=z,condition=cond,n=d['n'],fraction=d['area'],cut=d['cut'],largest_px=d['largest_px'],**test,passes_numeric_limits=acceptable(base,test)))
    im=np.repeat(np.uint8(np.clip((st[1].astype(float)-t['lo'])/(t['hi']-t['lo']),0,1)*255)[...,None],3,-1)
    b=base['body'];im[b]=im[b]*.5+[6,112,123]
    im[core.surface(b)]=[245,185,26]
    Image.fromarray(im).save(D/(name+'_signal_overlay.png'))
    np.savez_compressed(D/(name+'_signal_instances.npz'),labels=base['ids'])
    print(name,sum(not x['passes_numeric_limits'] for x in rows),flush=True)
    return rows
if __name__=='__main__':
    rows=[]
    for t in meta[4:]:
        rows+=run(t)
        pd.DataFrame(rows).to_csv(D/'signal_stress.csv',index=False)
