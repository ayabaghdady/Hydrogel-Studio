"""Independent distances and diagnosis limited to the old clean regression scenes."""
from studio.bt_probe import *
from matplotlib.figure import Figure
def run():
    rows=[];causes=[]
    scores=pd.read_csv(B/'regression_per_image.csv')
    for p in B.glob('regression_*'):
        if not p.is_dir():continue
        k,h=p.name[len('regression_'):].rsplit('_',1);m=cat[k]
        f=np.load(A/f'sim{h}_{k}'/'truth.npz');a=f['stack'];gt=f['labels']
        u=core.surface(gt>0)
        clean=run0(filtered(a,m,'auto'),m,mode='raw')
        labs=np.load(p/'auto_0.npz')
        for method in labs.files:
            l=labs[method];v=core.surface(l>0)
            tol=params[k]['sigma']
            if v.any():
                P=(ndi.distance_transform_edt(~u,sampling=m.dx)[v]<=tol).mean()
                R=(ndi.distance_transform_edt(~v,sampling=m.dx)[u]<=tol).mean()
                result=2*P*R/max(P+R,1e-12)
            else:result=0.
            ref=scores[(scores.key==k)&(scores.scene==int(h))&(scores.method==method)&(scores.rate==0)&(scores['mode']=='auto')].iloc[0]
            assert np.isclose(result,ref.boundary_f1)
            rows.append(dict(key=k,scene=h,method=method,dx=m.dx,tol_um=tol,tol_px=tol/m.dx,independent=result,bf1px=ref.bf1,bf2px=ref.bf2,bf3px=ref.bf3))
        x,y,v,frac=overlap(gt,labs['Modular']);ok=dict(assign(x,y,v,.5))
        for i,name in enumerate(f['shapes'],1):
            if i in ok:continue
            q=gt==i;state=np.bincount(clean['state'][q],minlength=4)/q.sum()
            hit=x==i
            reason=['material','measured','unresolved','open'][state.argmax()]
            if any(np.sum((y==j)&(frac>=.1))>1 for j in y[hit&(frac>=.1)]):reason='merge'
            elif np.sum(hit&(frac>=.1))>1:reason='split'
            causes.append(dict(key=k,scene=h,id=i,shape=name,dominant=reason,material=state[0],measured=state[1],unresolved=state[2],frame=state[3],clearance=core_distance(q,m.dx).max(),required=sampling(m)[2]))
    t=pd.DataFrame(rows);t.to_csv(B/'tolerance.csv',index=False)
    print(t[t.method=='Modular'].groupby('key')[['tol_um','tol_px','independent','bf1px','bf2px','bf3px']].mean())
    d=pd.DataFrame(causes);d.to_csv(B/'causes.csv',index=False)
    print(pd.crosstab(d['shape'],d.dominant))
    for k in list(cat)[:2]:
        fig=Figure(figsize=(15,10),layout='constrained')
        f=np.load(B/f'{k}_dev.npz')
        raw=np.load(D/k/'in0.npz')['raw']
        for ax,label0 in zip(fig.subplots(2,3).flat,['raw','normalized','gradient','Modular','Competition','Augment']):
            ax.imshow(raw,cmap='gray',vmin=np.percentile(raw,1),vmax=np.percentile(raw,99.5))
            if label0 in ('normalized','gradient'):ax.imshow(f[label0],cmap='inferno')
            if label0 in ['Modular','Competition','Augment']:ax.contour(f[label0]>0,[.5],colors='cyan',linewidths=.55)
            ax.set_title(label0);ax.axis('off')
        fig.savefig(B/f'{k}_panel.jpg')
    fig=Figure(figsize=(15,12),layout='constrained')
    for axes,k in zip(fig.subplots(5,4),cat):
        p=B/f'fresh_{k}_6';f=np.load(p/'truth.npz');gt=f['labels'];a=f['stack'];l=np.load(p/'auto_0.npz')
        for ax,name in zip(axes,['raw','truth','Modular','Competition' if k.startswith('C1') else 'Support']):
            if name=='raw':ax.imshow(a[len(a)//2],cmap='gray')
            elif name=='truth':ax.imshow(gt,cmap='nipy_spectral')
            else:ax.imshow(overlay(a[len(a)//2],l[name],gt)[:,:,::-1])
            ax.set_title(k+' | '+name);ax.axis('off')
    fig.savefig(B/'fresh.jpg')
if __name__=='__main__':run()
