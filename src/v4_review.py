"""Resume the pilot with new calibration only. All writes below results/v4_review."""
from v4 import *
import zipfile,hashlib
R=D.parent/'v4_review'
R.mkdir(exist_ok=True)
def checkpoint(name,items):
    files={str(f.relative_to(e.root)):hashlib.sha256(f.read_bytes()).hexdigest() for f in items}
    path=R/(name+'.json')
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(files,indent=2))
    tmp.replace(path)
def audit():
    for k,n in dict(geometry=360,volumes=84,planes=240,tuning=24,critical=840,impulse=1176,calibration=5).items():
        df=pd.read_csv(D/(k+'.csv'))
        assert len(df)==n and not df.duplicated().any(),k
    assert len(list(D.glob('*.npz')))==12
    for f in D.glob('*.npz'):
        with zipfile.ZipFile(f) as z:assert z.testzip() is None
        with np.load(f) as a:
            assert a['wall'].shape==(19,320,320) and np.array_equal(a['labels']>0,a['region']|a['partial'])
    checkpoint('pilot_verified',[f for f in D.rglob('*') if f.is_file()])
def axes(mask,dx):
    pts=cv2.findContours(mask.astype('uint8'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)[0]
    if not pts or len(max(pts,key=cv2.contourArea))<5:return np.array([np.nan]*2)
    return np.sort(cv2.fitEllipseDirect(max(pts,key=cv2.contourArea))[1])*dx/2
def bench(m,shape,dim,f,cal=True,version='V4',condition=None,seed=None):
    a,t,sp=phantom(shape,condition or ('translate' if cal else 'rotate'),dim==3,seed or (701 if cal else 1917))
    opened=shape=='open'
    if opened:
        a,t,sp=phantom('circle','base',dim==3,701)
        a[...,a.shape[-2]//2-4:a.shape[-2]//2+4,a.shape[-1]//2:]=950
        t[:]=0
    r,b=timed(a,dict(P,dz=sp[0]),m,version,factor=f)
    s=r['region']
    assert not r['added'].any() or version=='V3'
    v=old.validate(r,t,sp)
    axis=0.
    if dim==2 and not opened:
        axis=np.mean(abs(axes(s,sp[-1])/axes(t>0,sp[-1])-1))*100 if s.any() else 100.
        if not np.isfinite(axis):axis=100.
    topology=abs(nd.label(s)[1]-nd.label(t>0)[1])
    count=abs(v['instances']-v['true_instances'])
    loss=100*int(s.any()) if opened else abs(v['size_bias_pct'])+axis+100*(topology+count+1-v['instance_f1'])
    return dict(method=m,dim=dim,factor=f,shape=shape,version=version,empty=not s.any(),false_seal=opened and s.any(),
        topology_error=topology,count_error=count,axes_error_pct=axis if dim==2 and not opened else np.nan,
        loss=loss,missed=v['true_instances']-v['matched'],false=v['instances']-v['matched'],**v,**b)
def table(name,rows):
    df=pd.DataFrame(rows)
    dst=R/(name+'.csv')
    tmp=dst.with_suffix('.tmp')
    df.to_csv(tmp,index=False)
    tmp.replace(dst)
    checkpoint(name+'_done',[dst])
    return df
def tune():
    rows=[]
    for f in [.7,.85,1,1.075,1.15,1.225,1.30,1.45,1.6,1.9,2.2]:
        for m in methods:
            for dim in [2,3]:
                for shape in ['circle','touching','open']:
                    rows.append(bench(m,shape,dim,f))
        print(f,flush=True)
    a=table('extended',rows)
    best={}
    for m,g in a.groupby('method'):
        feasible=g.groupby('factor').filter(lambda d:not d.false_seal.any() and not d[d['shape']!='open'].empty and not d.loc[d['shape']!='open','empty'].any())
        best[m]=float(feasible.groupby('factor').loss.mean().idxmin())
    print(best)
    (R/'locked.json').write_text(json.dumps(best))
    checkpoint('locked_done',[R/'locked.json',R/'extended.csv'])
def locked():return json.loads((R/'locked.json').read_text())
def evaluate():
    rows=[]
    for m,f in locked().items():
        for dim in [2,3]:
            for shape in ['ellipse','elongated','connected','irregular']:
                for version in ['V3','V4']:
                    rows.append(bench(m,shape,dim,f,False,version))
    table('evaluation',rows)
if __name__=='__main__':
    audit()
    tune()
    evaluate()
