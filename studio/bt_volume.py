"""Calibrated 3D local hypotheses. No interpolation or forced association."""
from studio.bt_probe import *
from studio.targeted import archived
from matplotlib.figure import Figure
def volume():
    k='C3_AF555';m=cat[k];dx,s,r=sampling(m)
    sp=np.array([m.dz,m.dy,m.dx])
    scan=pd.read_csv(OUT/'targeted_review/scan.csv')
    scan.to_csv(B/'gap_scan.csv',index=False)
    rows=[]
    for z in scan.nlargest(6,'gap').z:
        samples=stack(m,z,2)
        left=archived(z-1)>0;right=archived(z+1)>0;obs=archived(z)>0
        for seed in ([0,202000,202001] if z==scan.loc[scan.gap.idxmax(),'z'] else [0]):
            a=samples.copy()
            if seed:
                a[1:4]=noisy(a[1:4],m,10,seed)
                a[[0,4]]=noisy(a[[0,4]],m,10,seed+100)
            h=filtered(a,m,'auto')
            # Isotropic in microns. One half-wall scale in all directions.
            v=ndi.gaussian_filter(h.astype('f'),sigma=r/sp,mode='reflect')
            med=np.median(v);mad=1.4826*np.median(abs(v-med))
            for n in (3,2):
                t=med+n*mad
                l,num=ndi.label(v<=t,structure=ndi.generate_binary_structure(3,1))
                edge=np.unique(np.concatenate([l[:,0].ravel(),l[:,-1].ravel(),l[:,:,0].ravel(),l[:,:,-1].ravel()]))
                closed=np.ones(num+1,bool);closed[edge]=False;closed[0]=False
                center=l[2]
                # Score largest laterally enclosed section across three or more sampled planes.
                candidate=closed.copy()
                for i in [1,3]:candidate&=np.bincount(l[i].ravel(),minlength=num+1)>0
                areas=np.bincount(center.ravel(),minlength=num+1)*candidate
                j=int(areas.argmax())
                mask=(center==j)&(j!=0)
                reach=(l==j)&(j!=0)
                boundary=core.surface(mask)
                raw=blur(h[2].astype('f'),s)
                step=np.median(raw[boundary])-np.median(raw[mask]) if mask.any() else np.nan
                # Archived detections are queried only after segmenting.
                gap=left&right&~obs
                hits=np.bincount(center[gap],minlength=num+1)
                allpx=np.bincount(center.ravel(),minlength=num+1)
                best=int(np.argmax(hits*candidate))
                local=np.bincount(center[gap],minlength=num+1);local[0]=0
                modal=local.argmax()
                diagnostic=dict(best_gap_iou=hits[best]*candidate[best]/max(1,gap.sum()+allpx[best]-hits[best]),gap_into_open=bool(modal and not closed[modal]),gap_coverage=hits[modal]/max(1,gap.sum()) if modal else 0)
                overlap0=lambda b:np.sum(b&mask)/max(1,np.sum(b|mask))
                rows.append(dict(z=z,seed=seed,scale=n,cut=t,n3=num,lateral_closed=closed.sum(),spanning=candidate.sum(),volume_um3=reach.sum()*np.prod(sp),cap_contact=reach[[0,-1]].any(),observed=obs.mean(),xy_fraction=mask.mean(),gap_iou=overlap0(gap),boundary_step=step,new_fraction=(mask&~obs).mean(),lateral_open_fraction=(~closed[center]&(center!=0)).mean()))
                rows[-1].update(diagnostic)
                if z==scan.loc[scan.gap.idxmax(),'z']:
                    np.savez_compressed(B/f'slab_{seed}_{n}.npz',component=reach,central_ids=center)
                    png(B/f'slab_{seed}_{n}.png',overlay(h[2],mask.astype('i')))
                del l,center,reach
            print(z,seed,flush=True)
    t=pd.DataFrame(rows);t.to_csv(B/'volume.csv',index=False)
    print(t[['z','seed','scale','xy_fraction','gap_iou','cap_contact']].to_string(index=False))
    fig=Figure(figsize=(15,10),layout='constrained')
    for axrow,(seed,group) in zip(fig.subplots(3,3),t[t.z==t.z.iloc[0]].groupby('seed')):
        z=t.z.iloc[0]
        for ax,n in zip(axrow[:2],[3,2]):
            ax.imshow(cv2.imread(str(B/f'slab_{seed}_{n}.png'))[:,:,::-1]);ax.axis('off');ax.set_title(f'Z{z} | {seed} | {n} robust scales')
        reach=np.load(B/f'slab_{seed}_2.npz')['component']
        yy,xx=np.where(reach[2])
        ax=axrow[2]
        if len(yy):
            y=int(np.median(yy));x=int(np.median(xx))
            ax.imshow(reach[:,y,max(0,x-45):x+45],interpolation='nearest',aspect=m.dz/m.dx,cmap='gray',vmin=0,vmax=1)
        ax.set_title('Local XZ | physical aspect | truncated slab')
    fig.savefig(B/'volume.png')
if __name__=='__main__':volume()
