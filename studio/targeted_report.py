from studio.targeted import *
from matplotlib.figure import Figure
from studio.backend import ROOT
assert (T/'rule.sha256').read_text()==hashlib.sha256(Path('studio/targeted.py').read_bytes()).hexdigest()
prior=pd.read_csv(Q/'metrics.csv').query("method=='Modular'")
ref=prior[prior.key.isin(['C2_AF555','C2bis_AF555'])]
d=pd.concat([pd.read_csv(x) for x in T.glob('pair*.csv')]+[ref,ref.assign(method='Trial')],ignore_index=True)
assert len(d)==520
ix=['native','key','seed','mode','rate']
old=prior.set_index(ix).sort_index()
new=d[d.method=='Modular'].set_index(ix).sort_index()
assert old.index.equals(new.index)
cols=['tp','fp','fn','iou','db','err_total_area','boundary_f1']
assert np.allclose(old[cols],new[cols],equal_nan=True)
d.to_csv(T/'metrics.csv',index=False)
f=pd.concat([pd.read_csv(x) for x in T.glob('full*.csv')])
print(f[f.seed>0].groupby(['key','method'])[['f1','iou','err_count','err_occupancy']].mean())

g=d.groupby(['native','method','rate','mode'])
s=g[['tp','fp','fn','splits','merges','gained','lost','delta_fp']].sum(min_count=1)
s['precision']=s.tp/(s.tp+s.fp);s['recall']=s.tp/(s.tp+s.fn);s['f1']=2*s.tp/(2*s.tp+s.fp+s.fn)
s=s.join(g[['iou','dice','boundary_f1','bf1px','bf2px','bf3px','err_count','err_density','err_total_area','err_occupancy','err_mean_a','err_mean_b','err_mean_perimeter','holes']].mean())
s['defined_count']=g.err_count.count()
s.to_csv(T/'summary.csv')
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
pd.DataFrame(rows).to_csv(T/'crossings.csv',index=False)
print(s.reset_index().query("native==False and mode=='auto' and rate==0").round(5).to_string(index=False))
fig=Figure(figsize=(15,10),layout='constrained')
axes=fig.subplots(2,3)
for axrow,k in zip(axes,['C1_DsRed','C1_Bright']):
    b=np.load(T/f'{k}_0.npz')
    raw=b['raw'];old=b['Modular'];new=b['Trial']
    low,high=np.percentile(raw,[1,99.7])
    h=pd.read_csv(T/f'{k}_0.csv')
    for ax,mask,title in zip(axrow,[old,new,new!=old],['Modular','Trial','Changed sections']):
        ax.imshow(raw,cmap='gray',vmin=low,vmax=high)
        ax.contour(mask>0,[.5],colors='orange' if title=='Changed sections' else 'cyan',linewidths=.6)
        ax.axis('off');ax.set_title(k+' '+title)
    for name,l in [('Modular',old),('Trial',new)]:
        morphology(l,cat[k].dx)[0].to_csv(T/f'{k}_{name}_geometry.csv',index=False)
    if k=='C1_Bright':
        y,x=np.where(old!=new)
        axrow[2].set(xlim=(x.min()-70,x.max()+70),ylim=(y.max()+70,y.min()-70))
        print(h[~h.passed])
    else:
        zoom=Figure(figsize=(13,12),layout='constrained')
        before=np.load(Q/f'final_{k}.npz')['Combined']
        for ax,i in zip(zoom.subplots(3,3).flat,h[h.added>0].added):
            y,x=np.where(before==i)
            a=np.s_[max(0,y.min()-45):y.max()+46,max(0,x.min()-45):x.max()+46]
            ax.imshow(raw[a],cmap='gray',vmin=low,vmax=high)
            ax.contour(before[a]==i,[.5],colors='orange',linewidths=2)
            if (new[a]==i).any():ax.contour(new[a]==i,[.5],colors='cyan',linewidths=.85)
            ax.set_title(f'{i} | prior {(before[a]==i).sum()} px | trial {(new[a]==i).sum()} px');ax.axis('off')
        zoom.savefig(T/'nine.png')
fig.savefig(T/'planar.png',dpi=150)
manifest=json.loads((D/'manifest.json').read_text())
assert all(hashlib.sha256((ROOT/k).read_bytes()).hexdigest()==v for k,v in manifest.items())
print('verified',len(manifest))
