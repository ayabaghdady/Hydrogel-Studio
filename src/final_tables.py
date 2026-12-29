from final_full import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
def summarize(d,keys):
    g=d.groupby(keys);a=g[['tp','fp','fn','splits','merges']].sum()
    a['precision']=a.tp/(a.tp+a.fp);a['recall']=a.tp/(a.tp+a.fn)
    a['f1']=2*a.tp/(2*a.tp+a.fp+a.fn);a['trials']=g.size();a['defined_iou']=g.iou.count()
    numbers=['iou','dice','boundary_f1','detector_f1','input_db','db']+[k for k in d if k.startswith('err_')]
    return a.join(g[numbers].mean()).reset_index()
def ci(d):
    # Stratified scene bootstrap. Replicates remain inside their parent scenes.
    rng=np.random.default_rng(411)
    ids=np.concatenate([j*3+rng.integers(0,3,size=(4000,3)) for j in range(5)],axis=1)
    rows=[];samples={}
    for (method,mode,r),g in d.groupby(['method','mode','rate']):
        a=g.groupby(['key','case'])[['tp','fp','fn','iou','err_total_area','err_count']].mean()
        assert len(a)==15
        t,p,n,x,e,c=a.to_numpy()[ids].mean(axis=1).T
        for name,val in dict(f1=2*t/(2*t+p+n),precision=t/(t+p),recall=t/(t+n),iou=x,area_error=e,count_error=c).items():
            samples[method,mode,r,name]=val
            rows.append([method,mode,r,name,*np.quantile(val,[.025,.975])])
    for r in rates:
        for name in ['f1','iou','area_error','count_error']:
            z=samples['Adaptive','auto',r,name]-samples['Watershed','median' if r else 'raw',r,name]
            rows.append(['Adaptive minus Watershed','paired',r,name,*np.quantile(z,[.025,.975])])
    pd.DataFrame(rows,columns=['method','mode','rate','metric','lower','upper']).to_csv(F/'intervals.csv',index=False)
def critical(d):
    rows=[]
    for group,g in d.groupby(['reference','case','method','mode']):
        if len(g)<7:continue
        for rep in range(3):
            s=g[(g.rep==rep)|(g.rate==0)].sort_values('rate')
            assert len(s)==7
            for k in [x for x in d if x.startswith('err_')]:
                v=s[k].values;bad=np.flatnonzero(v>.1)
                row=dict(zip(['reference','case','method','mode'],group),rep=rep,metric=k[4:],defined=np.isfinite(v).sum())
                state='no crossing' if np.isfinite(v).all() else 'incomplete' if np.isfinite(v).any() else 'undefined'
                if len(bad):
                    i=bad[0];state='clean bias' if i==0 else 'bracket' if np.isfinite(v[i-1]) else 'prior undefined'
                    row.update(first_rate=s.iloc[i].rate,input_db=s.iloc[i].input_db,processed_db=s.iloc[i].db,previous_input_db=s.iloc[i-1].input_db if state=='bracket' else np.nan,recoveries=(v[i+1:]<=.1).sum())
                rows.append(dict(**row,status=state))
    q=pd.DataFrame(rows);q.to_csv(F/'critical.csv',index=False)
    q.groupby(['reference','method','mode','metric','status']).input_db.agg(['size','median']).to_csv(F/'critical_summary.csv')
def main():
    d=pd.read_csv(F/'holdout.csv')
    assert len(d)==2100 and (d.tp+d.fn==11).all()
    clean0=d[(d.rate==0)&(((d.method!='Adaptive')&(d['mode']=='raw'))|((d.method=='Adaptive')&(d['mode']=='auto')))]
    a=summarize(clean0,['method']).sort_values('f1',ascending=False)
    a.to_csv(F/'clean.csv',index=False)
    print(a[['method','tp','fp','fn','splits','merges','precision','recall','f1','iou','err_count','err_total_area']].round(3).to_string(index=False))
    summarize(clean0,['key','method']).to_csv(F/'channels.csv',index=False)
    ci(d)
    scores=summarize(d,['method','mode','rate'])
    scores.to_csv(F/'noise.csv',index=False)
    for f in ['matched','hits']:
        q=pd.concat([pd.read_csv(x) for x in (F/'holdout').glob('*/'+f+'.csv')])
        q.to_csv(F/(f+'.csv'),index=False)
        if f=='hits':q.groupby(['method','mode','rate','shape']).hit.agg(['size','mean']).to_csv(F/'shape.csv')
        else:q.groupby(['method','mode','rate'])[['center_um','angle_deg']+[k for k in q if k.startswith('err_')]].agg(['mean','median','count']).to_csv(F/'geometry.csv')
    for file,metrics in [('accuracy',['precision','recall','f1','iou']),('errors',['err_count','err_total_area','err_mean_a','err_mean_b','err_mean_perimeter','err_mean_ellipse'])]:
        fig,axes=plt.subplots(len(metrics)//2,2,figsize=(13,4*len(metrics)//2),layout='constrained')
        for ax,k in zip(axes.flat,metrics):
            for method,mode in [('Adaptive','auto'),('Adaptive','raw'),('Adaptive','median'),('Watershed','median'),('Otsu','median'),('Watershed','raw')]:
                z=scores[(scores.method==method)&(scores['mode']==mode)]
                if file=='errors':z=z[z.rate>0]
                ax.plot(z.rate if file=='accuracy' else z.input_db,z[k],marker='o',ms=4,label=method+' '+mode)
            if file=='errors':
                ax.set_yscale('symlog',linthresh=.1);ax.invert_xaxis();ax.axhline(.1,ls=':',color='k')
            else:ax.set_ylim(0,1.02)
            ax.set_title(k);ax.grid(alpha=.22);ax.set_xlabel('Impulse fraction (%)' if file=='accuracy' else 'Mean input PSNR (dB)')
        axes[0,1].legend(fontsize=8);fig.savefig(F/(file+'.png'),dpi=140)
    s=pd.read_csv(F/'stress.csv')
    native=s[s.kind=='impulse']
    summarize(native,['mode','rate']).to_csv(F/'native_noise.csv',index=False)
    summarize(native,['key','mode','rate']).to_csv(F/'native_channels.csv',index=False)
    summarize(s[s.kind!='impulse'],['reference','kind']).to_csv(F/'invariance.csv',index=False)
    critical(pd.concat([d,native]))
if __name__=='__main__':main()
