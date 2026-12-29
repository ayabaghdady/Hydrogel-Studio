"""Known-reference errors, real-reference drift and geometric equivariance."""
from qc_native import *
from p2_trials import transforms
def errors(a,ref):
    return {'error_'+k:100*abs(a[k]-ref[k])/ref[k] if ref[k]>0 else np.nan
            for k in ['count','area_px2','density_mm2','occupancy_pct','theory_px2']}

def noise_curve(a,p,loc,truth=None):
    """Same permutation, amplitudes and PSNR for all methods; labels only for synthetic cases."""
    rows=[];ref={}
    key=loc['key']
    f=Q/'stress'/(key+'.csv')
    if f.exists():return
    if truth is not None:
        obj=dict(labels=truth,region=truth>0,components=1,wall=truth>0,uncertain=truth==0,accessible=truth==0,cut=0,gcut=0)
        gt,_=measure(obj,p['dx'],True)
    for seed in C['seeds']:
        for rate in [0]+C['rates']:
            b=corrupt(a,p['peak'],rate,seed) if rate else a
            ph=psnr(a,b,p['peak'])
            for kind in ['raw','median','bilateral']:
                x=prepare(b,p,kind)
                for method in methods:
                    r=run(x,p,method)
                    met,_=measure(r,p['dx'],True)
                    if not rate:ref[method,kind]=(met,r['region'],r['wall'])
                    clean,region,wall=ref[method,kind]
                    rows.append(dict(**loc,method=method,kind=kind,rate=rate,seed=seed,
                        reference='synthetic' if truth is not None else 'stability',
                        noise_hash=digest(b),input_psnr=ph,output_psnr=psnr(a,x,p['peak']),
                        clean_count=clean['count'],clean_area=clean['area_px2'],
                        region_stability=scores(r['region'],region)['dice'],wall_stability=scores(r['wall'],wall)['dice'],
                        **met,**errors(met,gt if truth is not None else clean)))
    write(pd.DataFrame(rows),f)
    print(key,len(rows),rss(),flush=True)

def critical(df):
    """First violation by decreasing input PSNR; retain nonmonotone recoveries and censored cases."""
    keys=['key','reference','method','kind','seed']
    out=[]
    for group,g in df.groupby(keys):
        for metric in [q for q in df if q.startswith('error_')]:
            t=g.sort_values('input_psnr',ascending=False).reset_index(drop=True)
            e=t[metric]; hit=np.flatnonzero(e>10)
            status='undefined' if e.isna().all() else 'incomplete' if e.isna().any() else 'not_crossed'
            hi=lo=np.nan;recover=0
            if len(hit):
                i=hit[0]
                if not i:status='clean_failure'
                else:
                    lo=t.input_psnr.iloc[i];hi=t.input_psnr.iloc[i-1]
                    status='first_rate_failure' if i==1 else 'bracket'
                    if e.iloc[:i].isna().any():status='missing_predecessor';hi=np.nan
                recover=int((e.iloc[i+1:]<=10).sum())
            out.append(dict(zip(keys,group),metric=metric,status=status,last_pass_db=hi,first_fail_db=lo,recoveries=recover))
    return pd.DataFrame(out)

def equivariance(a,p,loc):
    """Compare F(Tx) with T(Fx) on common support. Compare descriptors with known scaling."""
    rows=[];n=a.shape[0]
    for method in methods:
        def detect(b):return run(prepare(b,p,'bilateral'),p,method)
        base=detect(a);mb,_=measure(base,p['dx'],True)
        for tag,angle,s,delta in [('rotate90',90,1,0),('translate',0,1,round(p['width_um']/p['dx'])),
                                  ('scale',0,.78,0),('illumination',0,1,0),('contrast',0,1,0)]:
            mat=cv2.getRotationMatrix2D(((n-1)/2,(n-1)/2),angle,s)
            mat[:,2]+=delta
            def warp(img,mask=False):
                return cv2.warpAffine(img.astype('f'),mat,(n,n),flags=cv2.INTER_NEAREST if mask else cv2.INTER_LINEAR,
                      borderMode=cv2.BORDER_CONSTANT if mask else cv2.BORDER_REFLECT)
            b=warp(a)
            if tag=='illumination':b*=np.linspace(.75,1.25,n,dtype='f')
            if tag=='contrast':b=.75*b+.25*np.median(a)
            b=np.clip(b,0,p['peak'])
            support=warp(np.ones_like(a),True)>0
            r=detect(b);me,_=measure(r,p['dx'],True)
            rows.append(dict(**loc,method=method,transform=tag,scale=s,translation_px=delta,
                wall_equivariance=scores(r['wall']&support,(warp(base['wall'],True)>0)&support)['dice'],
                region_equivariance=scores(r['region']&support,(warp(base['region'],True)>0)&support)['dice'],
                count_change=me['count']-mb['count'],area_expected=mb['area_px2']*s*s,
                area_observed=me['area_px2'],area_ratio=me['area_px2']/(mb['area_px2']*s*s) if mb['area_px2'] else np.nan))
    write(pd.DataFrame(rows),Q/'stress'/(loc['key']+'_eq.csv'))

def main():
    for m in v.catalog().itertuples():
        p=calibrate(sample(m,0)[0],m)
        if m.key=='C2_AF555':
            for shape in ['ellipse','connected']:
                a,t,sp=phantom(shape,'base')
                noise_curve(a,p,dict(key='phantom_'+shape),t)
        a,loc=sample(m,1)
        noise_curve(a,p,loc)
        a,loc=sample(m,2)
        equivariance(a,p,loc)
    f=Q/'stress'
    df=pd.concat([pd.read_csv(x) for x in f.glob('*.csv') if not x.name.endswith('_eq.csv')],ignore_index=True)
    assert len(df)==1176 and df.groupby(['key','seed','rate']).noise_hash.nunique().max()==1
    write(df,Q/'impulse.csv')
    write(critical(df),Q/'critical.csv')
    write(pd.concat([pd.read_csv(x) for x in f.glob('*_eq.csv')]),Q/'equivariance.csv')
if __name__=='__main__':main()

