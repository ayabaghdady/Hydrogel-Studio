"""Parent-plane topology and weak signal evidence. No gap filling."""
from review_features import *
def norm(a):
    a=a.astype('f');l,h=np.percentile(a,[.5,99.8])
    return np.clip((a-l)/max(h-l,1e-8),0,1)
def regions(w):
    cc,n=nd.label(~w)
    border=core.frame_ids(cc,[0,1])
    return cc,(cc>0)&~np.isin(cc,border)
def examine(m,t):
    p=params[m.key]
    sl=np.s_[t.y:t.y+1024,t.x:t.x+1024]
    a=v.read_one(m,t.z)
    assert np.array_equal(a[sl],tifffile.imread(ML/'native'/(t.name+'.tif')))
    x=smooth(a,p)
    cut=core.threshold_otsu(x)
    w=x>cut
    cc,inside=regions(w)
    crop=cc[sl];cross=np.isin(crop,core.frame_ids(crop,[0,1]))&(crop>0)
    # A complete 2D candidate fits entirely within the review crop.
    complete=inside[sl]&~cross
    partial=inside[sl]&cross
    unknown=(crop>0)&~inside[sl]
    weak=(x[sl]>cfg['weak_ratio']*cut)&~w[sl] if cut>0 else np.zeros(crop.shape,bool)
    support=np.zeros_like(crop)
    adj=[]
    if m.Z>1:
        for delta in [-1,1]:
            b=v.read_one(m,t.z+delta)
            l=smooth(b,p)[sl]
            adj.append(l);support+=(l>cut)
    persistent=weak&(support==2)
    # Threshold sensitivity at fixed parent extent
    rows=[]
    for factor in [.6,.8,1,1.2,1.6]:
        ww=x>cut*factor
        _,closed=regions(ww)
        rows.append(dict(name=t.name,factor=factor,threshold=cut*factor,material_pct=ww.mean()*100,accessible_pct=100*(~ww&~closed).mean(),closed=nd.label(closed)[1],closed_pct=closed.mean()*100))
    result=dict(name=t.name,z=t.z,dx=m.dx,dz=m.dz,cut=cut,full_closed=nd.label(inside)[1],whole_in_view=len(np.unique(crop[complete])),partial_in_view=len(np.unique(crop[partial])),unknown_pct=100*unknown.mean(),weak_pixels=weak.sum(),both_neighbors=persistent.sum() if adj else np.nan,
        persistent_pct=100*persistent.sum()/weak.sum() if adj and weak.any() else np.nan)
    np.savez_compressed(D/(t.name+'_evidence.npz'),complete=complete,partial=partial,unresolved=unknown,weak=weak,adjacent_support=support,barrier=w[sl])
    fig,ax=plt.subplots(2,3,figsize=(13,9))
    ax[0,0].imshow(norm(a),cmap='gray')
    ax[0,0].add_patch(plt.Rectangle((t.x,t.y),1023,1023,fill=False,color='yellow'))
    ax[0,0].set_title('Native full plane')
    ax[0,1].imshow(norm(a[sl]),cmap='gray');ax[0,1].set_title('Native crop')
    rgb=np.repeat(norm(a[sl])[...,None],3,axis=-1)
    for mask,col in [(complete,[0,1,.6]),(partial,[0,.7,1]),(unknown,[.4,.2,.6]),(w[sl],[1,.55,.15])]:
        rgb[mask]=rgb[mask]*.45+.55*np.array(col)
    ax[0,2].imshow(rgb);ax[0,2].set_title('Parent topology • no radius cutoff')
    if adj:
        for u,l,name in zip([ax[1,0],ax[1,2]],adj,['Z−1','Z+1']):
            u.imshow(l,cmap='gray',vmin=0,vmax=max(cut*2,.001));u.set_title(name+' • same signal scale')
        u=norm(a[sl]);rgb=np.repeat(u[...,None],3,axis=-1)
        rgb[weak]=[1,.4,.15];rgb[persistent]=[.1,1,.7]
        ax[1,1].imshow(rgb);ax[1,1].set_title('Weak • green if supported on both planes')
    else:
        for u,q,name in zip(ax[1],[x[sl],x[sl]>cut,x[sl]<-cut],['Local response','Positive response','Negative response']):
            u.imshow(q,cmap='gray');u.set_title(name)
    for u in ax.flat:u.axis('off')
    fig.suptitle(f'{t.name}   Z{t.z} • green enclosed / blue truncated / purple unresolved / amber barrier')
    fig.tight_layout();fig.savefig(D/(t.name+'_context.png'));plt.close(fig)
    return result,rows
def main():
    stats=[];sensitivity=[]
    for m in v.catalog().itertuples():
        for t in manifest[manifest.key==m.key].itertuples():
            r,s=examine(m,t);stats.append(r);sensitivity.extend(s)
            print(t.name,r['cut'],r['whole_in_view'],r['partial_in_view'])
        pd.DataFrame(stats).to_csv(D/'parent.csv',index=False)
        pd.DataFrame(sensitivity).to_csv(D/'sweep.csv',index=False)
    stamp(D,'context_done',[D/'parent.csv',D/'sweep.csv',*D.glob('*_context.png'),*D.glob('*_evidence.npz')])
if __name__=='__main__':main()
