from studio.backend import *
from matplotlib.figure import Figure
p=OUT/'release'
d=pd.read_csv(p/'validation.csv')
print(len(d))
a=d.groupby(['dim','native','mode','method','rate'])
s=a[['tp','fp','fn','gained','lost','delta_fp']].sum(min_count=1)
s['precision']=s.tp/(s.tp+s.fp);s['recall']=s.tp/(s.tp+s.fn);s['f1']=2*s.tp/(2*s.tp+s.fp+s.fn)
s=s.join(a[['iou','dice','boundary_f1','assd_um','err_count','err_total_area','err_mean_a','err_mean_b','err_mean_perimeter','volume_error','porosity_error','surface_error']].mean())
s['valid_f1']=a.f1.count();s['sd_f1']=a.f1.std();s.to_csv(p/'scores.csv')
print(s.reset_index().query("mode=='auto' and rate in [0,10] and method in ['Modular','Local','Maps','Volume']").round(3)[['native','method','rate','tp','fp','fn','f1','iou','dice','err_count','volume_error']].to_string(index=False))
rows=[]
d['repeat']=d.seed%10
for key,g in d.groupby(['dim','native','key','method','mode']):
    for rep in [0,1]:
        t=g[(g.rate==0)|(g.repeat==rep)].sort_values('rate')
        for metric in (['err_count','err_mean_area','err_mean_perimeter','err_mean_a','err_mean_b','err_total_area','err_density','err_occupancy'] if key[0]==2 else ['err_count','volume_error','surface_error','porosity_error']):
            u=t.dropna(subset=[metric]);bad=u[u[metric]>.1]
            r=dict(zip(['dim','native','key','method','mode'],key),repeat=rep,metric=metric,valid=len(u),status='none' if len(u) else 'undefined')
            if len(bad):
                b=bad.iloc[0];r.update(status='baseline' if b.rate==0 else 'observed',rate=b.rate,input_db=b.input_db,filtered_db=b.db,error=b[metric],recovered=((u.rate>b.rate)&(u[metric]<=.1)).any())
            rows.append(r)
pd.DataFrame(rows).to_csv(p/'critical.csv',index=False)
fig=Figure(figsize=(15,9),layout='constrained')
for ax,metric in zip(fig.subplots(2,3).flat,['precision','recall','f1','iou','dice','err_total_area']):
    for name,g in s.reset_index().query("dim==2 and native==False and mode=='auto'").groupby('method'):
        ax.plot(g.rate,g[metric],'.-',label=name)
    ax.set(xlabel='Impulse (%)',ylabel=metric)
    if metric.startswith('err'):ax.axhline(.1,ls='--',color='red')
fig.axes[2].legend(loc='center left',bbox_to_anchor=(1,.5))
fig.suptitle('Generated sections | pooled objects and mean mask scores')
fig.savefig(p/'methods.png')
fig=Figure(figsize=(12,8),layout='constrained')
for ax,(dim,metric) in zip(fig.subplots(2,2).flat,[(2,'err_count'),(2,'err_mean_area'),(3,'volume_error'),(3,'surface_error')]):
    for (native,mode),g in d[(d.dim==dim)&d.method.isin(['Modular','Volume'])&(d.rate>0)].groupby(['native','mode']):
        j=g.groupby('rate')[['input_db',metric]].mean()
        ax.plot(j.input_db,j[metric],'.-',label=('Native stability' if native else 'Generated truth')+' '+mode)
    ax.set(xlabel='Mean input PSNR (dB)',ylabel=metric);ax.axhline(.1,ls='--',color='red');ax.legend()
fig.savefig(p/'psnr.png')
