from studio.refinement import *
from studio.archive import section_layers
from matplotlib.figure import Figure
def dev(job):
    k,z=job;m=cat[k]
    st=stack(m,z)
    a=st[len(st)//2];b=filtered(st,m,'auto')
    preds,rows,l,g,d=analyze(b,m)
    local=correction(b,m,d,False)['measured']
    w=classical0(b,m,'Watershed')
    water=w['labels']*w['body']
    old=preds['Modular'];new=preds['Combined']
    meas,t=morphology(new,m.dx)
    if len(meas):meas.to_csv(Q/f'{k}_objects.csv',index=False)
    if len(rows):pd.DataFrame(rows).to_csv(Q/f'{k}_proposals.csv',index=False)
    np.savez_compressed(Q/f'{k}_dev.npz',**preds,Local=local,Watershed=water,basins=l,**t)
    fig=Figure(figsize=(17,12),layout='constrained')
    for ax,name,v in zip(fig.subplots(3,3).flat,['Native','Blind filter','Sobel','Watershed','Local evidence','Modular','Proposals','Refined contours','IDs and ellipse fits'],[a,b[len(b)//2],g,water,local,old,l,new,new]):
        img=v if name in ['Native','Blind filter','Sobel'] else a
        ax.imshow(img,cmap='gray',vmin=np.percentile(img,.5),vmax=np.percentile(img,99.6))
        if v is water or v is local or v is old or v is new:
            ax.contour(v>0,[.5],colors='#36e7cf',linewidths=.65)
        if name=='Proposals':
            for reason,col in [('supported','lime'),('polarity','orange'),('weak','pink')]:
                mask=np.isin(l,[r['id'] for r in rows if r['reason']==reason])
                if mask.any():ax.contour(mask,[.5],colors=col,linewidths=.7)
        if name=='IDs and ellipse fits':
            from matplotlib.patches import Ellipse
            for r in meas.itertuples():
                ax.add_patch(Ellipse((r.x_px,r.y_px),2*r.a/m.dx,2*r.b/m.dx,angle=np.nan_to_num(r.angle_deg),fill=False,edgecolor='#fbab5a',lw=.5))
                ax.text(r.x_px,r.y_px,str(r.id),color='white',fontsize=6)
        ax.axis('off');ax.set_title(name)
    fig.suptitle(f'{k} Z{z} | candidate review only')
    fig.savefig(Q/f'{k}.jpg',dpi=138)
    r=dict(key=k,z=z,changed=(a!=b[len(b)//2]).mean(),sigma=params[k]['sigma'],dx=m.dx,raw_candidates=len(rows),unresolved=(d['state']==2).mean(),open=(d['state']==3).mean())
    for name,q in dict(**preds,Watershed=water,Local=local).items():r[name]=len(np.unique(q))-1;r[name+'_area']=(q>0).sum()*m.dx**2
    print(r,flush=True);return r
if __name__=='__main__':
    with ProcessPoolExecutor(2) as pool:r=list(pool.map(dev,zip(cat,[0,0,112,82,217])))
    pd.DataFrame(r).to_csv(Q/'dev.csv',index=False)
