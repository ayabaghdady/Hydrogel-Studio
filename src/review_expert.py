"""Disentangle archived shared rejection from independent detector outputs."""
from review_features import *
from review_context import regions,norm
def dice(a,b):
    return 2*(a&b).sum()/(a.sum()+b.sum()) if a.any() or b.any() else np.nan
def expert():
    rows=[];pol=[];samples=[];imgs=[]
    for m in v.catalog().itertuples():
        p=params[m.key]
        a=tifffile.imread(root/'results/v4_review/manual'/(m.key+'_native.tif'))
        R=root/'results/v4_review'
        f=smooth(a,p);branches,_=barriers(f,p)
        with np.load(R/f'{m.key}_Otsu_V4.npz') as data:
            ref={k:data[k] for k in ['wall','region','edge']}
        if m.key.startswith('C1_'):imgs.append((a,f,ref))
        for method,b in branches.items():
            with np.load(R/f'{m.key}_{method}_V4.npz') as q:
                _,c=regions(q['wall'])
                dist=core.distance(c,(m.dx,m.dx))
                cc,n=nd.label(c)
                keep=nd.maximum(dist,cc,np.arange(n+1))>=p['width_um']
                assert np.array_equal(c&keep[cc],q['region'])
                _,new=regions(b)
                rows.append(dict(key=m.key,method=method,edge_vs_otsu=dice(q['edge'],ref['edge']),wall_vs_otsu=dice(q['wall'],ref['wall']),
                    different_wall_px=(q['wall']!=ref['wall']).sum(),raw=n,max_radius=dist.max(),guard=p['width_um'],retained=nd.label(q['region'])[1],
                    same_retained=np.array_equal(q['region'],ref['region']),independent_vs_otsu=dice(b,branches['Otsu']),independent_closed=nd.label(new)[1]))
    pd.DataFrame(rows).to_csv(D/'expert.csv',index=False)
    m=list(v.catalog().itertuples())[0];p=params[m.key]
    im=v.read_one(m,0);resp=smooth(im,p)
    for name,x in [('DN',im),('local',resp)]:
        tiles=np.array_split(x,8)
        med=np.array([[np.median(t) for t in np.array_split(q,8,axis=1)] for q in tiles])
        pol.append(dict(name=name,min_tile_median=med.min(),max_tile_median=med.max(),tile_median_IQR=np.ptp(np.percentile(med,[25,75])),IQR_ratio=np.ptp(np.percentile(med,[25,75]))/np.ptp(np.percentile(x,[25,75]))))
    pd.DataFrame(pol).to_csv(D/'illumination.csv',index=False)
    b,br,_=imgs[0];d,dr,r=imgs[1]
    roi=r['region'];y,x=nd.maximum_position(nd.distance_transform_edt(roi))
    for label,q in [('Bright',b),('DsRed',d),('Bright relative',br),('DsRed relative',dr)]:
        for name,mask in [('inside DsRed candidate',roi),('DsRed support',r['wall']),('other',~(roi|r['wall']))]:
            samples.append(dict(signal=label,subset=name,N=mask.sum(),p10=np.percentile(q[mask],10),median=np.median(q[mask]),p90=np.percentile(q[mask],90)))
    pd.DataFrame(samples).to_csv(D/'paired_signal.csv',index=False)
    t=core.threshold_otsu(dr)
    compare=[]
    for mode,img in [('positive',br),('negative',-br),('absolute',abs(br))]:
        for f in [.8,1,1.2]:
            w=img>core.threshold_otsu(img)*f
            _,c=regions(w)
            compare.append(dict(polarity=mode,factor=f,wall_pct=100*w.mean(),enclosed=nd.label(c)[1],DsRed_overlap=dice(w,dr>t),inside_pct=100*w[roi].mean()))
    pd.DataFrame(compare).to_csv(D/'polarity.csv',index=False)
    fig,ax=plt.subplots(2,3,figsize=(14,9))
    for u,z,title in zip(ax.flat,[im,resp,b,d,dr>t],['Brightfield • full','Local signed contrast','Brightfield • expert field','DsRed • same coordinates','DsRed • local Otsu']):
        u.imshow(norm(z) if z.dtype!=bool else z,cmap='gray');u.axis('off');u.set_title(title)
    for u in [ax[0,2],ax[1,0],ax[1,1]]:
        u.contour(roi,levels=[.5],colors='#36ebe4',linewidths=1)
        u.axhline(y,color='orange',lw=.8)
    for lab,a in [('Bright',b),('DsRed',d)]:
        ax[1,2].plot(np.arange(len(a))*m.dx,a[y],label=lab,lw=.9)
    ax[1,2].fill_between(np.arange(len(b))*m.dx,0,m.peak,where=roi[y],alpha=.2,color='teal')
    ax[1,2].legend();ax[1,2].set(title=f'Native row {y} in expert crop',xlabel='Distance (µm)',ylabel='DN')
    fig.tight_layout();fig.savefig(D/'paired.png');plt.close(fig)
    # weak support inside visible interrupted rims, without accepting it as a bridge
    stamp(D,'expert_done',[D/f for f in ['expert.csv','illumination.csv','paired_signal.csv','polarity.csv','paired.png']])
if __name__=='__main__':expert()
