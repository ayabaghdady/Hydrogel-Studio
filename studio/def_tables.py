"""Aggregate immutable per-field comparisons. Undefined denominators stay missing."""
from pathlib import Path
import numpy as np,pandas as pd
from matplotlib.figure import Figure
import sys
R=Path('results/studio');F=R/'definitive';S=R/'selective';B=R/'boundary_trial'
def report(g):
    parts=[pd.read_csv(B/f'{g}_per_image.csv')] if g!='unseen' else []
    arms=['accept','comparison'] if g=='unseen' else ['edt','af','contrast']+(['comparison'] if g=='native' else [])
    for a in arms:
        parts.extend(pd.read_csv(p) for p in sorted((S/a).glob(g+'_*/scores.csv')))
    t=pd.concat(parts,ignore_index=True)
    by=['key','scene','mode','rate','rep']
    assert not t.duplicated(by+['method']).any()
    assert t.groupby(by)['hash'].nunique().eq(1).all()
    assert t.groupby(['key','scene','method','mode']).size().eq(13).all()
    if g in ['unseen','native']:
        assert t.groupby('method').size().loc[['Conv','ConvWS','Hybrid','RF','Sobel','Canny','Otsu','Watershed','Modular','EDT']].eq(390 if g=='unseen' else 130).all()
    t.to_csv(F/f'{g}_images.csv',index=False)
    errors=[c for c in t if c.startswith('err_')]
    rows=[];cross=[]
    def ratio(a,b):return a/b if b else np.nan
    for ix,d in pd.concat([t,t.assign(key='ALL')]).groupby(['key','method','rate','mode']):
        rec=dict(zip(['key','method','rate','mode'],ix))
        a,b,c=d[['tp','fp','fn']].sum();s=d.intersection.sum();u=d.union.sum()
        rec.update(tp=a,fp=b,fn=c,precision=ratio(a,a+b),recall=ratio(a,a+c),f1=ratio(2*a,2*a+b+c),iou=ratio(s,u),dice=ratio(2*s,u+s),splits=d.splits.sum(),merges=d.merges.sum(),n=len(d))
        for col in ['f1','iou','precision','recall','boundary_f1','input_db','db']+errors:
            v=d[col];rec['mean_'+col]=v.mean();rec['defined_'+col]=v.count()
            rec['worst_'+col]=v.max() if col in errors else v.min()
        rows.append(rec)
    for ix,d in t.groupby(['key','scene','method','mode']):
        for rep in [0,1]:
            q=d[(d.rate==0)|(d.rep==rep)].sort_values('rate')
            for col in errors:
                v=q[col].to_numpy();bad=np.flatnonzero(v>.1);valid=np.isfinite(v).sum()
                row=dict(zip(['key','scene','method','mode'],ix),rep=rep,metric=col,valid=valid,clean=v[0],status='none' if valid==7 else 'incomplete')
                if len(bad):
                    j=bad[0];u=q.iloc[j];row.update(status='baseline' if j==0 else 'observed' if valid==7 else 'observed with gaps',rate=u.rate,psnr=u.input_db,filtered=u.db,error=v[j],recovered=(v[j+1:]<=.1).any())
                cross.append(row)
    pd.DataFrame(cross).to_csv(F/f'{g}_critical.csv',index=False)
    scores=pd.DataFrame(rows);scores.to_csv(F/f'{g}_scores.csv',index=False)
    sub=scores[(scores['mode']=='auto')&(scores.rate==0)&(scores.key=='ALL')]
    print(g,sub[['method','n','tp','fp','fn','precision','recall','f1','iou','mean_boundary_f1','mean_err_count']].round(4).to_string(index=False))
    chosen=['Modular','EDT','Sobel','Canny','Otsu','Watershed','RF','Hybrid','Conv','ConvWS']
    if g=='unseen':
        trans=pd.concat([pd.read_csv(p) for p in (S/'accept').glob('*/translation.csv')])
        trans.to_csv(F/'translation.csv',index=False)
        print(trans.groupby('method')[['f1','iou']].mean())
    if g in ['unseen','native']:
        title='Synthetic ground truth' if g=='unseen' else 'Native stability relative to each clean mask'
        for fields,tag in [(['precision','recall','f1','iou','mean_boundary_f1'],'noise'),(['mean_err_count','mean_err_total_area','mean_err_mean_a','mean_err_mean_b','mean_err_mean_perimeter'],'psnr')]:
            fig=Figure(figsize=(18,8),layout='constrained');axes=fig.subplots(2,len(fields))
            fig.suptitle(title+' | pooled objects and pixels, field means for boundary and errors')
            for i,mode in enumerate(['raw','auto']):
                for j,col in enumerate(fields):
                    ax=axes[i,j]
                    for name in chosen:
                        q=scores[(scores['mode']==mode)&(scores.method==name)&(scores.key=='ALL')]
                        if tag=='psnr':q=q[q.rate>0]
                        ax.plot(q.rate if tag=='noise' else q.mean_input_db,q[col],'.-',label=name)
                    ax.set(title=mode+' / '+col.replace('mean_err_mean_','relative '),xlabel='Impulse %' if tag=='noise' else 'Mean input PSNR (dB)')
                    if tag=='psnr':ax.axhline(.1,ls=':',color='k');ax.set_yscale('symlog',linthresh=.1)
                    if j==len(fields)-1:ax.legend(loc='center left',bbox_to_anchor=(1,0.5))
            fig.savefig(F/f'{g}_{tag}.png')
if __name__=='__main__':
    for g in sys.argv[1:] or ['regression','fresh','unseen','native']:report(g)
