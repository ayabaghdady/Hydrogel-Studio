"""Audit abrupt changes using actual cross-section overlap, without filling gaps."""
from p3_index import *
def audit():
    k='C3_AF555';m=cat[k]
    data=pd.read_csv(R/'comparison.csv')
    g=data[data.key==k].sort_values('z')
    top=g[g.depth_um>=100].copy()
    top['jump']=top.occupancy_pct_02.diff().abs()
    zs=sorted(set([0,105,217,298,299,300,340,381]+list(top.nlargest(3,'jump').z)))
    fig,ax=plt.subplots(len(zs),4,figsize=(14,3.55*len(zs)),layout='constrained')
    rows=[]
    for j,z in enumerate(zs):
        p=loc(k,z);d=pd.read_csv(p/'evidence.csv')
        img=stack(m,z,0)[0];l=np.load(p/'geometry.npz')['labels']
        a=old/'provisional725'/k/p.name
        b=np.array(Image.open(a/'mask.png'))
        rgb=np.array(Image.open(p/'overlay.jpg'))
        for col,(im,name) in enumerate([(np.arcsinh(img.astype(float)/params[k]['noise']),'Native asinh'),(b,'02 state'),(np.array(Image.open(a/'overlay.jpg')),'02'),(rgb,'03')]):
            cell=ax[j,col]
            if col==0:cell.imshow(im,cmap='gray',vmin=0,vmax=np.arcsinh(m.peak/params[k]['noise']))
            elif col==1:cell.imshow(im,cmap='viridis',vmin=0,vmax=3)
            else:cell.imshow(im)
            cell.set_title(f'Z{z}  {z*m.dz:.1f} µm   '+name);cell.axis('off')
        for r in d[d.route=='primary'].nlargest(2,'pixels').itertuples():
            row=dict(z=z,id=r.id,pixels=r.pixels,prior=r.prior,stable=r.stable,edge_fraction=r.edge_fraction,rim=r.rim,axial=r.axial,contrast=r.contrast_native,resolved=r.resolved)
            for h in [z-1,z+1]:
                if h<0 or h>=m.Z:continue
                with np.load(old/'provisional725'/k/f'z{h:04d}'/'geometry.npz') as q:
                    adj=q['labels']
                idx=np.bincount(adj[l==r.id]);idx[0]=0
                row['prev_iou' if h<z else 'next_iou']=idx.max()/(r.pixels+(adj==idx.argmax()).sum()-idx.max()) if idx.max() else 0
            rows.append(row)
    fig.savefig(R/'transitions.jpg',dpi=123)
    pd.DataFrame(rows).to_csv(R/'transitions.csv',index=False)
    # Counts of primary gate failures on the pre-existing empty planes
    items=[]
    for t in data[data.objects_02==0].itertuples():
        e=pd.read_csv(root/t.path/'evidence.csv')
        primary=e[e.route=='primary']
        q=primary.nlargest(1,'pixels')
        row=dict(key=t.key,z=t.z,depth_um=t.depth_um,open02=t.open_fraction_02,span=t.native_span,objects03=t.objects)
        if len(q):row.update(q.iloc[0].to_dict())
        items.append(row)
    pd.DataFrame(items).to_csv(R/'empty_evidence.csv',index=False)
if __name__=='__main__':audit()
