"""Five-plane six-connected slab evidence at every known majority-loss event."""
from studio.sel_distance import *
from studio.targeted import archived
from studio.production import clean_slice
from matplotlib.figure import Figure
def run():
    k='C3_AF555';m=cat[k];r=sampling(m)[2];sp=np.array([m.dz,m.dy,m.dx])
    tab=pd.read_csv(B/'gap_scan.csv').query('gap>0')
    p=S/'slabs';p.mkdir(exist_ok=True)
    for z in tab.z:
        if (p/f'{z}.csv').exists():continue
        obs=archived(z)>0
        left=archived(z-1);right=archived(z+1)
        lost=(left>0)&(right>0)&~obs
        def majority(a):
            counts=np.bincount(a.ravel())
            return (np.bincount(a[lost],minlength=len(counts))>counts/2)[a]
        gap=lost&majority(left)&majority(right)
        assert np.isclose(gap.mean(),tab[tab.z==z].gap.iloc[0])
        stack0=np.stack([clean_slice(k,j) for j in range(z-2,z+3)])
        v=ndi.gaussian_filter(stack0.astype('f'),sigma=r/sp,mode='reflect')
        med=np.median(v);mad=1.4826*np.median(abs(v-med))
        rows=[];uncertain=np.zeros(obs.shape,'i')
        for n in [2,3]:
            l,num=ndi.label(v<=med+n*mad,structure=ndi.generate_binary_structure(3,1))
            edges=np.unique(np.concatenate([l[:,0].ravel(),l[:,-1].ravel(),l[:,:,0].ravel(),l[:,:,-1].ravel()]))
            hits=np.bincount(l[2][gap],minlength=num+1);hits[0]=0
            j=hits.argmax();q=(l==j)&(j!=0)
            a=q[2]
            side=j in edges and j>0
            caps=q[[0,-1]].any()
            cross=[ndi.label(layer)[1] for layer in q]
            through=all(cross[1:4])
            rim=core.surface(a)
            step=float(np.median(v[2][rim])-np.median(v[2][a])) if rim.any() else np.nan
            iou=(gap&a).sum()/(gap|a).sum()
            supported=not side and through and iou>=.5 and step>0
            if supported and n==2:uncertain[a]=int(j)
            rows.append(dict(z=z,scale=n,gap_px=gap.sum(),observed=obs.mean(),iou=iou,side=side,cap=caps,through=through,sections=' '.join(map(str,cross)),branch_hypothesis=max(cross)>1,possible_end=bool(j and not through),rise=step,volume_um3=q.sum()*sp.prod(),supported=supported,unobserved_px=(a&~obs).sum()))
            del l
        np.savez_compressed(p/f'{z}.npz',uncertain=uncertain,observed=obs,gap=gap)
        pd.DataFrame(rows).to_csv(p/f'{z}.csv',index=False)
        print(z,flush=True)
    df=pd.concat([pd.read_csv(x) for x in p.glob('*.csv')]).sort_values(['z','scale'])
    df.to_csv(S/'volumes.csv',index=False)
    print(df.groupby('scale')[['supported','side','cap','through','branch_hypothesis','possible_end']].sum())
    fig=Figure(figsize=(15,7),layout='constrained');axes=fig.subplots(2,1)
    for ax,(scale,t) in zip(axes,df.groupby('scale')):
        ax.bar(t.z.astype(str),t.iou,color=np.where(t.supported,'teal','orange'))
        ax.set(xlabel='Section Z',ylabel='Gap IoU',ylim=(0,1.05),title=f'{scale} robust scales | teal supported hypotheses, orange unresolved')
    fig.savefig(S/'volumes.png')
if __name__=='__main__':run()
