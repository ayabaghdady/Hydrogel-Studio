from pathlib import Path
import pandas as pd,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

S=Path('results/studio/science')
d=pd.read_csv(S/'trials.csv')
rows=[]
keys=['native','key','method','mode']
for tag,g in d.groupby(keys):
    for col in d.columns:
        if not col.startswith('err_'):continue
        q=g.dropna(subset=[col]).sort_values('rate')
        bad=q[col]>.1
        status='undefined' if q.empty else 'no observed exceedance'
        out={}
        if bad.any():
            r=q[bad].iloc[0]
            status='above at baseline' if r.rate==0 else 'first observed exceedance'
            out=dict(rate=r.rate,input_db=r.input_db,filtered_db=r.db,error=r[col],returns_below=bool((~bad[q.rate>r.rate]).any()))
        rows.append(dict(zip(keys,tag),metric=col,status=status,defined=len(q),**out))
pd.DataFrame(rows).to_csv(S/'crossings.csv',index=False)
d.groupby(['native','method','mode','rate'])[['f1','iou','err_count','err_mean_area']].agg(['mean','std','count']).to_csv(S/'dispersion.csv')
a=pd.read_csv(S/'summary.csv')
fig,axes=plt.subplots(2,3,figsize=(14,7),layout='constrained')
for j,mode in enumerate(['raw','median','auto']):
    for name,q in a[(~a.native)&(a['mode']==mode)].groupby('method'):
        axes[0,j].plot(q.rate,q.f1,'o-',label=name)
        axes[1,j].plot(q.db,100*q.err_mean_area,'o-',label=name)
    axes[0,j].set(title=mode,xlabel='Impulse rate (%)',ylabel='Pooled object F1',ylim=(0,1.05))
    axes[1,j].axhline(10,ls='--',color='gray')
    axes[1,j].set(xlabel='Mean output PSNR (dB)',ylabel='Mean area error (%)')
axes[0,0].legend()
fig.suptitle('Generated geometries • five cases • infinite PSNR omitted')
fig.savefig(S/'noise.png')
fig,axes=plt.subplots(5,4,figsize=(10,12),layout='constrained')
for i,p in enumerate(sorted(S.glob('generated_*.npz'))):
    with np.load(p) as q:
        image=q['st'][len(q['st'])//2]
        for ax,key in zip(axes[i],['truth','Modular','Supported','Logistic']):
            a=q['truth']>0;b=q[key]>0
            ax.imshow(image,cmap='gray')
            ax.imshow(np.stack((a^b,a&b,a&~b,.65*(a|b)),axis=-1))
            if i==0:ax.set_title(key)
            ax.set(xticks=[],yticks=[])
        axes[i,0].set_ylabel(p.stem[10:])
fig.suptitle('Generated masks • green overlap, red extra pixels, magenta missed pixels')
fig.savefig(S/'generated.png')
