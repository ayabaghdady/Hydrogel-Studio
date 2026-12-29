"""Candidate RF predictors only. No fitted transform, labels or model."""
from hyb_classical import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
D=root/'results/native_review'
D.mkdir(exist_ok=True)
manifest=pd.read_csv(ML/'manifest.csv')
def features(a,p,peak,dz=None):
    """ZYX or YX. Return XY maps. Spatial derivatives in physical units."""
    mid=a.shape[0]//2 if a.ndim==3 else None
    y=a[mid] if mid is not None else a
    x=y.astype('f')/peak
    dx=p['dx'];s=p['sigma']/dx
    f=smooth(y,p);edges,g=barriers(f,p)
    maps=dict(DN=y,relative=f,gradient=g,canny=edges['Canny'])
    for k in (1,2):
        sig=k*s
        mu=nd.gaussian_filter(x,sig)
        sd=np.sqrt(np.clip(nd.gaussian_filter(x*x,sig)-mu*mu,0,None))
        maps[f'mean{k}']=mu;maps[f'std{k}']=sd
        yy,xx=np.gradient(mu,dx)
        aa,ab=np.gradient(yy,dx);_,bb=np.gradient(xx,dx)
        maps[f'lap{k}']=aa+bb
        maps[f'ridge{k}']=.5*(aa+bb-np.hypot(aa-bb,2*ab))
    # Local structure-tensor coherence, dimensionless.
    gy,gx=np.gradient(f,dx)
    aa,bb,ab=[nd.gaussian_filter(u,2*s) for u in (gx*gx,gy*gy,gx*gy)]
    maps['coherence']=np.hypot(aa-bb,2*ab)/(aa+bb+1e-12)
    maps['texture']=np.sqrt(nd.gaussian_filter((x-maps['mean1'])**2,2*s))
    if mid is not None:
        z=a.astype('f')/peak
        scale=[p['sigma']/dz,s,s]
        u=nd.gaussian_filter(z,scale)
        maps['z_slope']=(u[mid+1]-u[mid-1])/(2*dz)
        maps['z_difference']=x-(z[mid-1]+z[mid+1])/2
        maps['vol_std']=np.sqrt(np.maximum(nd.gaussian_filter(z*z,scale)[mid]-u[mid]**2,0))
        maps['vol_gradient']=np.sqrt(sum(v[mid]**2 for v in np.gradient(u,dz,dx,dx)))
    return maps
def main():
    stats=[];redundancy=[]
    for m in v.catalog().itertuples():
        p=params[m.key]
        for t in manifest[manifest.key==m.key].itertuples():
            with v.czifile.CziFile(str(root/m.source)) as c:
                a=np.stack([v.read(c,m,z)[t.y:t.y+1024,t.x:t.x+1024].copy() for z in range(t.z-2,t.z+3)]) if m.Z>1 else v.read(c,m,0)[t.y:t.y+1024,t.x:t.x+1024]
            assert np.array_equal(a[2] if m.Z>1 else a,tifffile.imread(ML/'native'/(t.name+'.tif')))
            f=features(a,p,m.peak,m.dz)
            vec=[]
            for k,x in f.items():
                assert x.shape==(1024,1024) and np.isfinite(x).all()
                vec.append(x[::4,::4].ravel())
                lo,md,hi=np.percentile(x.astype('f'),[1,50,99])
                stats.append(dict(name=t.name,feature=k,p01=lo,median=md,p99=hi,sd=x.std(),dx=m.dx,dz=m.dz,sigma_um=p['sigma']))
            corr=np.corrcoef(vec)
            for i,k in enumerate(f):
                for h,l in enumerate(list(f)[:i]):
                    redundancy.append(dict(name=t.name,A=k,B=l,r=corr[i,h]))
            # Checkpoint a 192² center example per field. Recompute full maps on demand.
            np.savez_compressed(D/(t.name+'_features.npz'),**{k:x[416:608,416:608] for k,x in f.items()})
            if t.name.endswith('_0'):
                fig,ax=plt.subplots(3,4,figsize=(13,10))
                keys=['DN','relative','gradient','canny','mean2','std2','texture','coherence']+(['vol_gradient','vol_std','z_slope','z_difference'] if m.Z>1 else ['lap1','ridge1','lap2','ridge2'])
                for u,k in zip(ax.flat,keys):
                    x=f[k].astype('f');l,h=np.percentile(x,[.5,99.5])
                    u.imshow(x,cmap='gray' if k in ['DN','canny'] else 'viridis',vmin=l,vmax=max(h,l+1e-8))
                    u.axis('off');u.set_title(k)
                fig.suptitle(f'{m.key} • Z{t.z} • feature previews, each independently stretched')
                fig.tight_layout();fig.savefig(D/(m.key+'_features.png'));plt.close(fig)
        pd.DataFrame(stats).to_csv(D/'features.csv',index=False)
        pd.DataFrame(redundancy).to_csv(D/'redundancy.csv',index=False)
        print(m.key)
    stamp(D,'features_done',[D/'features.csv',D/'redundancy.csv',*D.glob('*_features.*')])
if __name__=='__main__':main()
