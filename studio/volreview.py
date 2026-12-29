"""Layer correspondence and quality summary, no tuning."""
from studio.voltest import *
from mod_model import region
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def links(a,b,s,g):
    both=(a>0)&(b>0)
    pairs,f=np.unique(np.stack((a[both],b[both]),1),axis=0,return_counts=True)
    for (i,j),n in zip(pairs,f):
        u,v=a==i,b==j
        dist=np.linalg.norm(np.r_[s[0],(np.argwhere(u).mean(0)-np.argwhere(v).mean(0))*s[1:]])
        ring=v^nd.binary_erosion(v)
        yield dict(source=i,target=j,iou=n/(u|v).sum(),distance_um=dist,area_ratio=v.sum()/u.sum(),rim_gradient=g[ring].mean(),split=(pairs[:,0]==i).sum()>1,merge=(pairs[:,1]==j).sum()>1)
if __name__=='__main__':
    data=pd.read_csv(out/'scores.csv')
    rows=[]
    for name,q in data.groupby(['key','kind','mode']):
        for m in ['err_count','volume_error','surface_error','porosity_error']:
            z=q.sort_values('rate').dropna(subset=[m])
            h=z[z[m]>.1]
            rows.append(dict(key=name[0],kind=name[1],mode=name[2],metric=m,defined=len(z),first_rate=h.rate.min(),input_db=h.input_db.iloc[0] if len(h) else np.nan,filtered_db=h.filtered_db.iloc[0] if len(h) else np.nan,recovered=bool((z[z.rate>h.rate.min()][m]<=.1).any())))
    pd.DataFrame(rows).to_csv(out/'crossings.csv',index=False)
    fig,ax=plt.subplots(3,5,figsize=(14,9))
    edges=[];counts=[]
    for r,(k,z) in enumerate([('C2_AF555',112),('C2bis_AF555',82),('C3_AF555',217)]):
        a=np.load(out/(k+'.npy'));m=cat[k];s=np.array([m.dz,m.dy,m.dx])
        p=out/(k+'_native')
        f=np.load(p/'vol0.npz')
        def extract(n):
            return np.stack([region(a[i-n:i+n+1],m)[0] for i in range(1,len(a)-1)])
        xy=extract(0);ctx=extract(1)
        np.savez_compressed(p/'sections.npz',independent=xy,context=ctx)
        for t,L in [('2D',xy),('2.5D',ctx)]:
            for j,b in enumerate(L):
                counts.append(dict(key=k,z=z+j-7,method=t,parents=b.max(),enclosed=(b>0).mean(),enclosed3d=(f['labels'][j+1]>0).mean()))
                if j:
                    g=np.hypot(*np.gradient(a[j+1].astype(float),*s[1:]))
                    edges.extend(dict(key=k,z=z+j-7,method=t,**e) for e in links(L[j-1],b,s,g))
        for j,(title,img) in enumerate(zip(['Native','2D parents','2.5D parents','3D open','3D enclosed + unresolved'],[a[8],xy[7],ctx[7],f['open'][8],f['labels'][8]+.5*f['unresolved'][8]])):
            ax[r,j].imshow(img,cmap='gray' if not j else 'viridis',interpolation='nearest')
            ax[r,j].set_title(title if r==0 else '')
            ax[r,j].set_xticks([]);ax[r,j].set_yticks([])
        ax[r,0].set_ylabel(k+' Z'+str(z))
    fig.tight_layout();fig.savefig(out/'sections.png')
    pd.DataFrame(edges).to_csv(out/'edges.csv',index=False)
    pd.DataFrame(counts).to_csv(out/'sections.csv',index=False)
    fig,ax=plt.subplots(2,2,figsize=(11,8))
    for j,k in enumerate(['synthetic','native']):
        for mode,q in data[data.kind==k].groupby('mode'):
            t=q.groupby('rate').mean(numeric_only=True)
            ax[0,j].plot(t.index,t.dice,'o-',label=mode)
            for _,w in q.groupby('key'):
                ax[1,j].scatter(w.filtered_db,100*w.porosity_error,s=12,label=mode)
        ax[0,j].set(title=k+' | defined enclosed Dice',xlabel='Impulse %',ylim=(-.02,1.05))
        ax[0,j].legend()
        ax[1,j].axhline(10,ls='--',color='red')
        ax[1,j].set(xlabel='Filtered PSNR (dB)',ylabel='Void fraction error (%)')
    fig.tight_layout();fig.savefig(out/'noise.png')

