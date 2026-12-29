from auto_stress import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
def run():
    noise=pd.concat([pd.read_csv(x) for x in D.glob('*_noise.csv')],ignore_index=True)
    probe=pd.concat([pd.read_csv(x) for x in D.glob('*_probe.csv')],ignore_index=True)
    assert len(noise)==425 and len(probe)==550
    noise.to_csv(D/'native_stress.csv',index=False)
    probe.to_csv(D/'small_stress.csv',index=False)
    matched=noise[noise.condition.isin(['impulse1','contrast','ramp','rotate','scale'])]
    matched.groupby('method').agg(mean=('iou','mean'),sd=('iou','std'),worst=('iou','min'),mean_abs_count_change=('dn','mean'),empty=('n',lambda x:(x==0).sum())).to_csv(D/'matched_stability.csv')
    curves=noise[noise.condition.str.startswith('impulse')&noise.method.isin(core.methods+['Local'])].copy()
    curves['rate']=curves.condition.str[7:].astype(int)
    curves['stable']=(curves.iou>=.7)&(curves.dn<=.3)&(curves.da<=.2)&(curves.n>0)
    rows=[]
    for (name,k),df in curves.groupby(['name','method']):
        ok=df.stable.to_numpy()
        first=np.flatnonzero(~ok)
        j=first[0] if first.size else len(df)
        rows.append(dict(name=name,method=k,last_prior_stable_db=df.iloc[j-1].psnr_noisy if j else None,first_unstable_db=df.iloc[j].psnr_noisy if j<len(df) else None,later_recoveries=ok[j:].sum(),unstable_from_first=bool(j==0)))
    pd.DataFrame(rows).to_csv(D/'psnr_brackets.csv',index=False)
    fig,ax=plt.subplots(1,2,figsize=(12,4),layout='constrained')
    for k,g in curves.groupby('method'):
        ax[0].plot(g.groupby('rate').iou.mean(),marker='o',label=k)
    for k,g in curves[curves.method=='Otsu'].groupby('name'):
        ax[1].plot(g.rate,g.psnr_median,marker='o',label=k)
    for a,title,y in zip(ax,['Mean overlap with clean mask across 5 fields','After 3 x 3 median filtering'],['IoU (empty = 0)','PSNR vs native (dB)']):
        a.set(title=title,xlabel='Impulse rate (%)',ylabel=y);a.legend(fontsize=8);a.grid(alpha=.2)
    fig.savefig(D/'noise.png',dpi=135)
    for name in ['config','implementation','inputs']:
        paths_={'config':[root/'configs/auto01.json',root/'configs/hybrid_review.json',root/'results/native_adapt/locked.json'],'implementation':list((root/'src').glob('auto_*.py'))+[root/'src'/f for f in ('active_native.py','active_forest.py','semantic_round2.py','hyb_classical.py','seg_v4.py')],'inputs':[root/'data/annotations'/n for n in files]+[O/'forest.npy',ML/'manifest.csv']}[name]
        (D/(name+'_sha.json')).write_text(json.dumps({x.relative_to(root).as_posix():sha(x) for x in paths_},indent=2))
if __name__=='__main__':run()
