"""Bounded V4 experiments. No historical segmentation checkpoints."""
from qc_native import sample,prepare,calibrate,measure,rss,psnr,digest
import seg_v4 as e, p2_core as old, p2_data as data
from p2_trials import phantom,shapes,corrupt
from scipy import ndimage as nd
import pandas as pd,numpy as np,cv2,json,time,psutil,sys
D=e.root/'results/v4'
D.mkdir(exist_ok=True)
cfg=e.cfg
methods=e.methods
cat=list(data.catalog().itertuples())
params={m.key:calibrate(sample(m,0)[0],m) for m in cat}
if __name__=='__main__':pd.DataFrame(params).T.to_csv(D/'calibration.csv')
P=params['C2_AF555']
def save(rows,name):
    df=pd.DataFrame(rows)
    df.to_csv(D/(name+'.csv'),index=False)
    return df

def segment(a,p,method,version='V4',**kw):
    sp=(p['dx'],)*2 if a.ndim==2 else (p['dz'],p['dx'],p['dx'])
    if version=='V3':
        m=next(m for m in cat if m.key==p.get('key','C2_AF555'))
        return old.detect(a,sp,data.profile(m)[0],method)
    if kw.pop('log',False):a=np.log1p(np.maximum(a.astype('f')-np.percentile(a,10),0)/(3*p['noise']))
    return e.detect(a,sp,p['sigma']*kw.pop('scale',1),method,radius=kw.pop('radius',p['width_um']),**kw)

def timed(*args,**kw):
    t=time.perf_counter()
    r=segment(*args,**kw)
    return r,dict(seconds=time.perf_counter()-t,peak_process_MiB=rss())

def trial(shape,cond,dim,method,case,version='V4',kind='raw',seed=42,**kw):
    a,t,sp=phantom(shape,cond,dim==3,seed)
    if case.startswith('shell'):
        d=nd.distance_transform_edt(t==0,sampling=sp)
        a=950+21000*nd.gaussian_filter(((d>0)&(d<=float(case[5:]))).astype('f'),.39/np.array(sp))+np.random.default_rng(seed).normal(0,230,a.shape)
    p=dict(P,dz=sp[0])
    r,b=timed(prepare(a,p,kind),p,method,version,**kw)
    v=old.validate(r,t,sp)
    return dict(shape=shape,condition=cond,dim=dim,method=method,case=case,version=version,
      absolute=abs(v['size_bias_pct']),missed=v['true_instances']-v['matched'],false=v['instances']-v['matched'],
      voxel_measure=np.prod(sp),true_size=(t>0).sum()*np.prod(sp),pred_size=r['region'].sum()*np.prod(sp),**b,**v)

def settings():
    return json.loads((D/'frozen.json').read_text())

def study():
    rows=[]
    for f in cfg['threshold_grid']:
        for shape in ['circle','touching']:
            for method in methods:
                rows.append(trial(shape,'translate',2,method,str(f),factor=f,seed=701))
    df=save(rows,'tuning')
    df['loss']=df.absolute+100*(1-df.instance_f1)+100*(1-df.dice)
    best={m:float(g.groupby('case').loss.mean().idxmin()) for m,g in df.groupby('method')}
    (D/'frozen.json').write_text(json.dumps(best))
    print(best)
    rows=[]
    for dim in [2,3]:
        for shape in shapes:
            for m in methods:
                for ver in ['V3','V4']:
                    rows.append(trial(shape,'base',dim,m,'paired',ver,**(dict(factor=best[m]) if ver=='V4' else {})))
                if shape in ['ellipse','connected','irregular','elongated']:
                    rows.append(trial(shape,'rotate',dim,m,'holdout',factor=best[m],seed=903))
                if shape in ['ellipse','connected']:
                    probes=dict(log=dict(log=True),tails=dict(localize=False),blur=dict(scale=2),radius=dict(radius=0),
                        closing=dict(gap=1.5),low=dict(factor=.95),high=dict(factor=1.05),global_floor=dict(grid=1),
                        median={},bilateral={},**{'shell0.90':{},'shell2.90':{}})
                    if m in methods[:2]:probes['gradient']=dict(grad_factor=1.5)
                    if m=='Watershed':
                        for n in cfg['neck_grid']:
                            for k in (1,3):probes[f'neck{n}_marker{k}']=dict(neck=n,marker=k)
                    for name,kw in probes.items():
                        rows.append(trial(shape,'base',dim,m,name,kind=name if name in ['median','bilateral'] else 'raw',**dict({'factor':best[m]},**kw)))
            save(rows,'geometry')
            print(dim,shape,len(rows))
if __name__=='__main__':study()
