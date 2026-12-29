from studio.associate import *
from matplotlib.figure import Figure
from studio.backend import ROOT
import hashlib,json
d=pd.read_csv(Q/'metrics.csv')
g=d.groupby(['native','method','rate','mode'])
s=g[['tp','fp','fn','splits','merges','gained','lost','delta_fp']].sum(min_count=1)
s['precision']=s.tp/(s.tp+s.fp);s['recall']=s.tp/(s.tp+s.fn);s['f1']=2*s.tp/(2*s.tp+s.fp+s.fn)
s=s.join(g[['iou','dice','boundary_f1','bf1px','bf2px','bf3px','err_count','err_density','err_total_area','err_occupancy','err_mean_a','err_mean_b','err_mean_perimeter','holes']].mean())
s['defined_count']=g.err_count.count()
s.to_csv(Q/'summary.csv')
m=pd.read_csv(Q/'matches.csv')
m.groupby(['native','method','rate','mode'])[['err_area','err_perimeter','err_a','err_b']].mean().to_csv(Q/'matched_errors.csv')
v=pd.read_csv(OUT/'release/validation.csv')
v=v[(v.dim==3)&v.native]
v['repeat']=v.seed%10
v.groupby(['key','mode','rate'])[['ref','count','volume_error','surface_error']].agg(['mean','count']).to_csv(Q/'volume_missing.csv')
rows=[]
for keys,group in d.groupby(['key','native','method','mode']):
    for rep in [0,1]:
        t=group[(group.rate==0)|(group.rep==rep)].sort_values('rate')
        for metric in ['err_count','err_density','err_total_area','err_occupancy','err_mean_a','err_mean_b','err_mean_perimeter','err_mean_area']:
            u=t.dropna(subset=[metric]);bad=u[u[metric]>.1]
            rec=dict(zip(['key','native','method','mode'],keys),repeat=rep,metric=metric,valid=len(u),status='none' if len(u) else 'undefined')
            if len(bad):
                b=bad.iloc[0];rec.update(status='baseline' if b.rate==0 else 'observed',rate=b.rate,input_db=b.input_db,filtered_db=b.db,error=b[metric],recovered=((u.rate>b.rate)&(u[metric]<=.1)).any())
            rows.append(rec)
pd.DataFrame(rows).to_csv(Q/'crossings.csv',index=False)
fig=Figure(figsize=(15,9),layout='constrained')
for ax,metric in zip(fig.subplots(2,3).flat,['err_total_area','err_mean_perimeter','err_mean_a','err_mean_b','volume_error','surface_error']):
    vol=metric in v.columns and metric in ('volume_error','surface_error')
    data=v if vol else d[~d.native]
    for (name,mode),group in data[data.rate>0].groupby(['method','mode']):
        y=group.dropna(subset=[metric]).groupby('rate').agg(x=('input_db','mean'),val=(metric,'mean'),n=(metric,'count'))
        ax.plot(y.x,y.val*100,'o-' if mode=='auto' else '.--',label=name+' '+mode)
        if vol:
            for a in y.itertuples():ax.annotate(f'n={int(a.n)}',(a.x,a.val*100),fontsize=8)
    ax.axhline(10,ls=':',color='red');ax.set(xlabel='Mean input PSNR (dB)',ylabel=metric+' (%)',title='Native ROI stability · defined only' if vol else 'Generated truth · clean omitted (∞ dB)')
    ax.legend(fontsize=8)
fig.savefig(Q/'psnr.png')
fig=Figure(figsize=(14,11),layout='constrained')
k='C1_DsRed';p=OUT/'release'/k
a=np.load(p/'in0.npz')['raw'];h=np.load(Q/f'final_{k}.npz');b=h['Combined'];old=h['Modular']
for ax,i in zip(fig.subplots(3,3).flat,np.setdiff1d(b,old)):
    yy,xx=np.where(b==i);x=int(xx.mean());y=int(yy.mean());tile=np.s_[max(0,y-145):y+145,max(0,x-145):x+145]
    ax.imshow(a[tile],cmap='gray',vmin=1100,vmax=2450)
    ax.contour(old[tile]>0,[.5],colors='cyan',linewidths=.6)
    ax.contour(b[tile]==i,[.5],colors='#ffcb62',linewidths=1)
    ax.set_title(f'Trial ID {i}  ·  XY {x}, {y} px');ax.axis('off')
fig.suptitle('DsRed additions in gold · previous measured contours in cyan · no independent labels')
fig.savefig(Q/'dsred_additions.jpg',dpi=115)
h=json.loads((OUT/'release/manifest.json').read_text())
assert all(hashlib.sha256((ROOT/k).read_bytes()).hexdigest()==v for k,v in h.items())
print('Original manifest unchanged',len(h))
print(s.reset_index().query("native==False and mode=='auto' and rate==0").round(4).to_string(index=False))
