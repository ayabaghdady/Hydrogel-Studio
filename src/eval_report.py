"""Aggregate evaluation without ranking native images by pseudo-truth."""
from eval_metrics import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
def pool_scores(d,keys):
    s=d.groupby(keys)
    a=s[['tp','fp','fn','splits','merges']].sum()
    a['images']=s.size()
    for z in ['','30','70']:
        t,p,n=[s[k+z].sum() for k in ['tp','fp','fn']]
        a['precision'+z]=t/(t+p);a['recall'+z]=t/(t+n);a['f1'+z]=2*t/(2*t+n+p)
    for k in ['iou','dice','boundary_f1','detector_f1','partial_included','exterior_included']+[k for k in d if k.startswith('err_')]:
        a[k]=s[k].mean()
    a['iou_sd']=s.iou.std();a['iou_min']=s.iou.min();a['defined_iou']=s.iou.count()
    return a.reset_index()
def cross(d):
    rows=[]
    for group,g in d.groupby(['case','key','reference','method','mode']):
        g=g.sort_values('rate')
        for metric in [k for k in d if k.startswith('err_')]:
            values=g[metric].to_numpy()
            bad=np.flatnonzero(values>.1)
            i=int(bad[0]) if len(bad) else None
            status='undefined' if not np.isfinite(values).any() else 'incomplete' if not np.isfinite(values).all() else 'not crossed'
            obj=dict(zip(['case','key','reference','method','mode'],group),metric=metric[4:])
            if i is not None:
                status='already above at zero' if not i else 'bracket' if np.isfinite(values[i-1]) else 'prior undefined'
                obj.update(first_rate=g.iloc[i].rate,first_input_db=g.iloc[i].input_db,first_processed_db=g.iloc[i].db,previous_db=g.iloc[i-1].input_db if status=='bracket' else np.nan,recoveries=(values[i+1:]<=.1).sum())
            rows.append(dict(**obj,status=status,defined=np.isfinite(values).sum()))
    result=pd.DataFrame(rows)
    result.to_csv(E/'critical.csv',index=False)
    result.groupby(['reference','key','method','mode','metric','status']).size().to_csv(E/'crossing_counts.csv')
def charts(g,d):
    colors=plt.cm.tab10(np.arange(9))
    for title,metrics in [('accuracy',['precision','recall','f1','iou']),('measurement',['err_count','err_total_area','err_mean_perimeter','err_mean_a','err_mean_b','err_mean_ellipse'])]:
        fig,ax=plt.subplots(len(metrics),2,figsize=(14,3.15*len(metrics)),layout='constrained')
        for j,mode in enumerate(['raw','median']):
            for i,metric in enumerate(metrics):
                a=ax[i,j]
                for k,color in zip(alg,colors):
                    z=g[(g.method==k)&(g['mode']==mode)]
                    x=z.rate
                    if title=='measurement':
                        x=d[(d.method==k)&(d['mode']==mode)&(d.rate>0)].groupby('rate').input_db.mean()
                        z=z[z.rate>0]
                    a.plot(x,z[metric],marker='.',color=color,label=k,lw=1.6)
                a.set_title(mode+'   '+metric);a.grid(alpha=.22)
                if title=='measurement':
                    a.invert_xaxis();a.set_yscale('symlog',linthresh=.1);a.axhline(.1,ls=':',color='k');a.set_xlabel('Mean input PSNR (dB)')
                else:a.set_ylim(-.03,1.03);a.set_xlabel('Impulse noise (%)')
        ax[0,1].legend(loc='upper left',bbox_to_anchor=(1,1))
        fig.savefig(E/(title+'.png'),dpi=135);plt.close(fig)
def aggregate():
    def gather(name):
        return pd.concat([pd.read_csv(x) for x in sorted(E.glob('*/'+name+'.csv')) if x.stat().st_size>4],ignore_index=True)
    d=gather('scores');t=d[d.reference=='truth'];s=d[d.reference=='stability']
    assert len(t)==15*126 and len(s)==26*126 and (t.tp+t.fn==9).all()
    assert not d.duplicated(['case','reference','method','mode','rate']).any()
    assert s[(s.ref_count==0)&(s['count']==0)].iou.isna().all()
    assert d[d.ref_count==0].err_count.isna().all()
    d.to_csv(E/'scores.csv',index=False)
    hits=gather('shapes');hits.groupby(['key','method','mode','rate','shape']).hit.agg(['sum','size','mean']).to_csv(E/'shape_recall.csv')
    ma=gather('matches')
    ma.to_csv(E/'matched_geometry.csv',index=False)
    ma.groupby(['domain','reference','method','mode','rate'])[['center_um','angle_deg','err_area','err_perimeter','err_a','err_b','err_ellipse']].agg(['mean','median','count']).to_csv(E/'matched_summary.csv')
    raw=t[(t.rate==0)&(t['mode']=='raw')]
    summary=pool_scores(raw,['method']).sort_values('f1',ascending=False)
    summary.to_csv(E/'clean.csv',index=False)
    print(summary[['method','tp','fp','fn','precision','recall','f1','iou','dice','boundary_f1','detector_f1','splits','merges']].round(3).to_string(index=False))
    pool_scores(t,['key','method','mode','rate']).to_csv(E/'by_channel.csv',index=False)
    g=pool_scores(t,['method','mode','rate'])
    g.to_csv(E/'noise.csv',index=False)
    pool_scores(s,['domain','key','method','mode','rate']).to_csv(E/'stability.csv',index=False)
    pool_scores(s[s.domain=='native'],['method','mode','rate']).to_csv(E/'native.csv',index=False)
    cross(d);charts(g,t)
    sparse=pd.concat([pd.read_csv(x) for x in E.glob('*_sparse.csv')])
    assert len(sparse)==18
    sparse.to_csv(E/'sparse.csv',index=False)
if __name__=='__main__':aggregate()
