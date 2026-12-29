"""Candidate-generating alternatives. No pore acceptance or learned labels."""
from hyb_audit import *
from time import perf_counter
def plane(m,j):
    z=round((m.Z-1)*(.57 if j==0 else .83))
    # Central and offset fields share Config 1 channel coordinates.
    x,y=[(n-1024)//2 if j==0 else (n-1024)*3//4 for n in (m.X,m.Y)]
    return v.read_one(m,z)[y:y+1024,x:x+1024].copy(),(x,y,z)
def smooth(a,p,tiled=False):
    """Fixed physical local scale, identical finite kernels with sufficient halo."""
    s=p['sigma']/p['dx'];b=cfg['background_widths']*p['width_um']/p['dx']
    def filt(x):
        f=x.astype('f')
        bg=nd.gaussian_filter(f,b,truncate=4)
        return nd.gaussian_filter(np.arcsinh((f-bg)/(np.abs(bg)+3*p['noise'])),s,truncate=4)
    if not tiled:return filt(a)
    out=np.empty_like(a,dtype='f')
    margin=int(np.ceil(4*b)+np.ceil(4*s))
    for y in range(0,len(a),512):
        for x in range(0,a.shape[1],512):
            u,v=max(0,y-margin),max(0,x-margin)
            patch=filt(a[u:y+512+margin,v:x+512+margin])
            out[y:y+512,x:x+512]=patch[y-u:y-u+512,x-v:x-v+512]
    return out
def barriers(x,p):
    sp=(p['dx'],)*2
    g,keep=core.gradient(x,sp)
    t=core.threshold_otsu(g)
    strong=keep&(g>t)
    can=core.follow(keep&(g>t*cfg['weak_ratio']),strong,np.ones((3,3),bool))
    # Otsu uses the signal distribution. Watershed partitions below-background
    # basins, a separate polarity hypothesis. Neither modifies edge methods.
    return {'Sobel':strong,'Canny':can,'Otsu':x>core.threshold_otsu(x),'Watershed':x>=0},g
def topology(w,p,split=False):
    cc,n=nd.label(~w)
    exterior=np.isin(cc,core.frame_ids(cc,[0,1]))&~w
    closed=(~w)&~exterior
    lab,count=nd.label(closed)
    stats=dict(components=count,open_pct=100*exterior.mean(),enclosed_pct=100*closed.mean(),barrier_pct=100*w.mean())
    if split and count:
        sp=(p['dx'],)*2;dist=core.distance(closed,sp)
        for k in cfg['neck_sigma']:
            labels,seeds=core.bodies(closed,dist,sp,p['sigma'],True,k,2)
            assert np.array_equal(labels>0,closed)
            stats['IDs_'+str(k)]=labels.max()
            if k==1:lab=labels
    stats['ids']=lab.max()
    return dict(barrier=w,open=exterior,enclosed=closed,labels=lab),stats
def calc(m,j):
    key=m.key;p=params[key];a,(x,y,z)=plane(m,j)
    start=perf_counter();f=smooth(a,p);duration=perf_counter()-start
    tiled=smooth(a,p,True)
    err=float(np.abs(f-tiled).max())
    assert np.array_equal(tiled,f),err
    masks,g=barriers(f,p)
    rows=[];saved=dict(native=a,signal=f,gradient=g)
    for name,w in masks.items():
        start=perf_counter()
        out,d=topology(w,p,name=='Watershed')
        assert (out['open']|out['enclosed']|w).all()
        saved.update({name+'_'+k:t for k,t in out.items()})
        rows.append(dict(key=key,field=j,z=z,x=x,y=y,dx=m.dx,method=name,signal_seconds=duration,topology_seconds=perf_counter()-start,tiled_error=err,**d))
    stem=key+'_'+str(j)
    np.savez_compressed(H/(stem+'.npz'),**saved)
    pd.DataFrame(rows).to_csv(H/(stem+'.csv'),index=False)
    stamp(H,stem+'_done',[H/(stem+'.npz'),H/(stem+'.csv'),Path(__file__)])
    print(stem,[r['components'] for r in rows],flush=True)
def main():
    files=[]
    for m in v.catalog().itertuples():
        for j in range(2):
            stem=m.key+'_'+str(j)
            log=H/(stem+'_done.json')
            if not log.exists() or not all(sha(root/k)==h for k,h in json.loads(log.read_text()).items()):calc(m,j)
            files.append(H/(stem+'.csv'))
    pd.concat([pd.read_csv(f) for f in files]).to_csv(H/'classical.csv',index=False)
    stamp(H,'classical_done',[H/'classical.csv',*H.glob('C*done.json')])
if __name__=='__main__':main()
