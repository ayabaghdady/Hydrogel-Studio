"""Paired native volume comparisons at the largest nested context."""
from v4_images import *
def sections():
    rows=[]
    for m in cat[2:]:
        key=m.key
        a,loc=sample(m,1,320,19)
        p=dict(params[key],key=key)
        sp=(m.dz,m.dx,m.dx)
        fig,ax=plt.subplots(5,3,figsize=(12,13))
        for i,method in enumerate(methods):
            r,t=timed(a,p,method,'V3')
            rows.append(dict(key=key,method=method,version='V3',closed=nd.label(r['region'])[1],partial=nd.label(r['partial'])[1],wall=r['wall'].mean(),**t))
            with np.load(R/f'{key}_{method}.npz') as f:
                if i==0:assert np.array_equal(f['native'],a)
                w=f['wall']
                rows.append(dict(key=key,method=method,version='V4',closed=nd.label(f['region'])[1],partial=nd.label(f['partial'])[1],wall=w.mean()))
            for j in range(3):
                cut=lambda b:np.take(b,a.shape[j]//2,j)
                aspect=1 if not j else m.dz/m.dx
                im=cut(norm(a))
                if not i:
                    ax[0,j].imshow(im,cmap='gray',aspect=aspect)
                    ax[0,j].set_title(['XY','XZ','YZ'][j])
                rgb=np.repeat(im[...,None],3,axis=-1)
                u,v=cut(r['wall']),cut(w)
                for mask,c in [(u&~v,[1,.4,0]),(v&~u,[0,.8,1]),(u&v,[.4,1,.4])]:
                    rgb[mask]=rgb[mask]*.35+.65*np.array(c)
                ax[i+1,j].imshow(rgb,aspect=aspect)
            ax[i+1,0].set_ylabel(method)
        for u in ax.flat:u.set_xticks([]);u.set_yticks([])
        fig.suptitle(f'{key}   V3 only orange   V4 only blue   common green   |   material hypotheses')
        fig.tight_layout();fig.savefig(R/(key+'_sections.png'));plt.close(fig)
        table('paired_volume',rows)
        print(key)
if __name__=='__main__':sections()
