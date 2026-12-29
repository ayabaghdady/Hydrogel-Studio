"""Native signal adaptation, separate from V4. No pore labels used."""
from v4_review import *
import phase1_v3 as v
import tifffile
N=D.parent/'native_adapt'
N.mkdir(exist_ok=True)
def write(name,rows):
    df=pd.DataFrame(rows)
    tmp=N/(name+'.tmp')
    df.to_csv(tmp,index=False)
    tmp.replace(N/(name+'.csv'))
    return df
def mark(name,files):
    path=N/(name+'.json')
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps({f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in files},indent=2))
    tmp.replace(path)
def verify():
    hashes=json.loads((R/'complete.json').read_text())
    for name,value in hashes.items():assert hashlib.sha256((e.root/name).read_bytes()).hexdigest()==value,name
    for m in cat:
        assert not tifffile.imread(R/'manual'/(m.key+'_unmarked.tif')).any()
    mark('verified',[R/'complete.json',e.root/'src/seg_v4.py'])
def field(m,i,n=384,depth=1):
    x,y=[0,m.X-n,0][i],[0,0,m.Y-n][i]
    z=round([.23,.43,.72][i]*(m.Z-1))
    h=depth//2
    with v.czifile.CziFile(str(e.root/m.source)) as c:
        a=np.stack([v.read(c,m,k)[y:y+n,x:x+n].copy() for k in range(z-h,z+h+1)]).squeeze()
    return a,dict(key=m.key,field=i,x=x,y=y,z=z,depth=depth,width=n,sha=digest(a))
def profile(a,p):
    x=a.astype('f')
    blocks=x.reshape(8,len(a)//8,8,len(a)//8)
    l,h=np.percentile(blocks,[10,90],axis=(1,3))
    widths=v.profiles(x,1)
    return dict(p01=np.percentile(x,1),p50=np.median(x),p99=np.percentile(x,99),saturated=(x>=p['peak']).mean(),
        noise=v.noise(x),bg_range=np.ptp(l),local_span=np.median(h-l),peak_width_um=np.median([q[2] for q in widths])*p['dx'] if widths else np.nan)
def transform(a,p,mode,kind):
    x=prepare(a,p,kind)
    if mode=='log':return np.log1p(np.maximum(x-np.percentile(x,10),0)/(3*p['noise']))
    if mode=='linear':return x
    if mode=='reverse':return -x
    # local contrast over four calibration widths in physical coordinates
    sp=([p['dz']] if x.ndim==3 else [])+[p['dx']]*2
    bg=nd.gaussian_filter(x,4*p['width_um']/np.array(sp))
    if mode=='negative':return bg-x
    if mode=='positive':return x-bg
    return (x-bg)/(abs(bg)+3*p['noise'])
def apply(a,p,c,m='Otsu',factor=None,**kw):
    return segment(transform(a,p,c['mode'],c['kind']),p,m,factor=c['factor'] if factor is None else factor,**kw)
def dice(a,b):return old.scores(a,b)['dice']
def evidence(a,p):
    # Independent central finite differences on smoothed native DN.
    x=nd.gaussian_filter(a.astype('f'),p['sigma']/p['dx'])
    g=np.hypot(*np.gradient(x,p['dx']))
    return g>e.threshold_otsu(g)
def quality(wall,target,p):
    band=nd.binary_dilation(e.surface(wall),structure=e.footprint((p['dx'],)*2,max(p['sigma'],p['dx'])))
    if not band.any() or not wall.any() or wall.all():return np.nan
    return np.corrcoef(band.ravel(),target.ravel())[0,1]
def calibration():
    verify()
    rows=[];locked_params={}
    for m in cat:
        p=params[m.key]
        a,loc=field(m,0)
        target=evidence(a,p)
        b=np.clip(a*np.linspace(.75,1.25,len(a),dtype='f'),0,p['peak'])
        modes=['linear','reverse','positive','negative','relative'] if m.key=='C1_Bright' else ['linear','log','relative','reverse']
        for mode in modes:
            for kind in ['raw','median','bilateral']:
                x,y=[transform(u,p,mode,kind) for u in (a,b)]
                for f in [.6,.8,1.,1.2,1.4,1.6]:
                    r,s=[segment(u,p,'Otsu',factor=f) for u in (x,y)]
                    q=quality(r['wall'],target,p)
                    stability=dice(r['wall'],s['wall'])
                    rows.append(dict(**loc,mode=mode,kind=kind,factor=f,transition_corr=q,stability=stability,
                        score=max(q,0)*stability,wall=r['wall'].mean(),cut=r['cut']))
        df=write('calibration',rows)
        t=df[df.key==m.key]
        # reverse fluorescence is an unranked falsification control
        if m.key!='C1_Bright':t=t[t['mode']!='reverse']
        win=t.loc[t.score.idxmax()]
        locked_params[m.key]=dict(mode=win['mode'],kind=win.kind,factor=float(win.factor),score=float(win.score),**{k:float(p[k]) for k in ['sigma','width_um','dx','noise']},k=int(p['k']))
        print(m.key,locked_params[m.key])
    (N/'locked.json').write_text(json.dumps(locked_params,indent=2))
    mark('calibration_done',[N/'locked.json',N/'calibration.csv'])
def choices():return json.loads((N/'locked.json').read_text())
if __name__=='__main__':calibration()
