from studio.refinement import *
from matplotlib.figure import Figure
from matplotlib.patches import Ellipse
def panel(k,z):
    m=cat[k]
    a=stack(m,z);st=filtered(a,m,'auto')
    preds,r,l,g,d=analyze(st,m)
    old=preds['Modular'];new=preds['Combined']
    orig=np.load(Q/f'{k}_dev.npz')
    assert np.array_equal(old,orig['Modular'])
    df=pd.DataFrame(r)
    if len(df):df.to_csv(Q/f'final_{k}_proposals.csv',index=False)
    t,loops=morphology(new,m.dx)
    t.to_csv(Q/f'final_{k}_geometry.csv',index=False)
    np.savez_compressed(Q/f'final_{k}.npz',**preds,**loops)
    raw=a[len(a)//2]
    fig=Figure(figsize=(17,12),layout='constrained')
    for ax,name in zip(fig.subplots(2,2).flat,['Modular','Gradient basin review','Trial contours','Trial ellipse fits and IDs']):
        ax.imshow(raw,cmap='gray',vmin=np.percentile(raw,1),vmax=np.percentile(raw,99.7))
        if name=='Gradient basin review':
            for key,color in [('supported','#21e9ab'),('weak','#ffab26'),('polarity','#ff4c89')]:
                mask=np.isin(l,[u['id'] for u in r if u['reason']==key])
                if mask.any():ax.contour(mask,[.5],colors=color,linewidths=.9)
        elif name.startswith('Trial ellipse'):
            for q in t.itertuples():
                ax.add_patch(Ellipse((q.x_px,q.y_px),q.a*2/m.dx,q.b*2/m.dx,angle=np.nan_to_num(q.angle_deg),fill=False,edgecolor='#ffe95e',lw=.8))
                ax.text(q.x_px,q.y_px,str(q.id),color='white',fontsize=7)
        else:
            body=old if name=='Modular' else new
            ax.contour(body>0,[.5],colors='cyan',linewidths=.7)
            if name!='Modular':
                added=body>old.max()
                if added.any():ax.contour(added,[.5],colors='#ffce62',linewidths=1)
        ax.axis('off');ax.set_title(name)
    fig.suptitle(k+'   |   Review: green supported, orange weak, pink polarity   •   Trial: gold additions')
    fig.savefig(Q/f'final_{k}.jpg',dpi=144)
    rec=dict(key=k,z=z)
    for name,p in preds.items():rec[name]=len(np.unique(p))-1;rec[name+'_pixels']=int((p>0).sum())
    print(rec,flush=True)
    return rec
if __name__=='__main__':
    out=[panel(k,z) for k,z in zip(cat,[0,0,112,82,217])]
    pd.DataFrame(out).to_csv(Q/'final_native.csv',index=False)
