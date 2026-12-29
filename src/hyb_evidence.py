"""Acquire registration evidence, visual comparisons and unlabelled stability."""
from hyb_classical import *
from hyb_annotations import decode
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
def image(a):
    l,h=np.percentile(a,[.3,99.9])
    return np.clip((a.astype(float)-l)/max(h-l,1e-8),0,1)
def align():
    """Translation-only, phase peak on windowed DN. Score held overlap vs fixed offsets."""
    rows=[];fig,ax=plt.subplots(2,3,figsize=(11,7))
    for j in [0,1]:
        a,b=[image(np.load(H/f'{k}_{j}.npz')['native']) for k in ['C2_AF555','C2bis_AF555']]
        a,b=[nd.gaussian_filter(x,2) for x in [a,b]]
        win=np.outer(np.hanning(len(a)),np.hanning(len(a)))
        def ft(x):return np.fft.rfft2((x-x.mean())*win)
        q=ft(a)*ft(b).conj()
        cross=np.fft.irfft2(q/np.maximum(abs(q),1e-9))
        shift=np.array(np.unravel_index(cross.argmax(),cross.shape))
        shift=np.where(shift>512,shift-1024,shift)
        def aligned(s):
            b1=nd.shift(b,s,order=0,cval=np.nan)
            ok=np.isfinite(b1)
            return np.corrcoef(a[ok],b1[ok])[0,1],np.nan_to_num(b1)
        r,c=aligned(shift)
        controls=[aligned(shift+delta)[0] for delta in [(128,0),(-128,0),(0,128),(0,-128)]]
        rows.append(dict(field=j,y=int(shift[0]),x=int(shift[1]),raw=aligned([0,0])[0],aligned=r,offset_max=max(controls)))
        for u,x,title in zip(ax[j],[a,b,np.stack([a,c,c],-1)],['Config 2','Config 2bis','Translation overlay']):
            u.imshow(x,cmap='gray');u.axis('off');u.set_title(title)
    fig.tight_layout();fig.savefig(ML/'alignment.png');plt.close(fig)
    pd.DataFrame(rows).to_csv(ML/'alignment.csv',index=False);print(rows)
def panels():
    rows=[]
    for key,p in params.items():
        fig,ax=plt.subplots(2,6,figsize=(20,7))
        for j in [0,1]:
            with np.load(H/f'{key}_{j}.npz') as f:
                a=image(f['native'])
                ax[j,0].imshow(a,cmap='gray');ax[j,0].set_title('Native • '+str(j))
                ax[j,1].imshow(image(f['signal']),cmap='gray');ax[j,1].set_title('Local contrast')
                for i,m in enumerate(core.methods,2):
                    w=f[m+'_barrier'];reg=f[m+'_enclosed'];lab=f[m+'_labels']
                    rgb=np.repeat(a[...,None],3,axis=-1)
                    rgb[w]=.35*rgb[w]+.65*np.array([1,.48,.12])
                    rgb[reg]=.35*rgb[reg]+.65*np.array([.08,.82,1])
                    ax[j,i].imshow(rgb)
                    sizes=np.bincount(lab.ravel())[1:]
                    ax[j,i].set_title(f'{m} • {len(sizes)} IDs')
                    for k in np.argsort(sizes)[-5:]:
                        y,x=nd.center_of_mass(lab==k+1)
                        ax[j,i].text(x,y,str(k+1),color='white',fontsize=8,bbox=dict(facecolor='black',pad=1))
                    rows.append(dict(key=key,field=j,method=m,ids=len(sizes),median_px=np.median(sizes) if len(sizes) else np.nan,one_pixel=(sizes==1).sum(),max_px=max(sizes,default=0)))
        for u in ax.flat:u.axis('off')
        fig.suptitle(key+'    Orange barriers • cyan interior hypotheses • up to five largest IDs numbered • no acceptance decision')
        fig.tight_layout();fig.savefig(H/(key+'.png'),dpi=105);plt.close(fig)
    pd.DataFrame(rows).to_csv(H/'sizes.csv',index=False)
def test():
    item=pd.read_csv(ML/'manifest.csv').iloc[0].to_dict()
    doc=dict(name=item['name'],sha=item['sha'],reviewer='test',schema=1,runs=[[20490,1,1,1],[20491,2,4,0]])
    a,b=decode(doc,item)
    assert a[20,10]==b[20,10]==1 and np.isin(a,[1,2,3]).sum()==1
    try:decode(dict(doc,runs=[[0,1,4,1]]),item)
    except ValueError:pass
    else:raise ValueError('invalid label accepted')
    for key in params:
        for j in [0,1]:
            with np.load(H/f'{key}_{j}.npz') as data:
                for m in core.methods:
                    assert np.array_equal(data[m+'_labels']>0,data[m+'_enclosed'])
                    assert np.all(data[m+'_open'].astype(int)+data[m+'_enclosed']+data[m+'_barrier']==1)
    print('Importer and mask checks passed')
if __name__=='__main__':
    test();align();panels()
    stamp(H,'evidence',[ML/'alignment.csv',ML/'alignment.png',H/'sizes.csv',*H.glob('*.png')])
