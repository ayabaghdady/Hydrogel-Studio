"""Calibrated views. Colors describe algorithmic hypotheses only."""
from native_adapt import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
def df(name):return pd.read_csv(N/(name+'.csv'))
def gray(a):
    l,h=np.percentile(a,[.5,99.8])
    return np.clip((a.astype(float)-l)/max(1,h-l),0,1)
def color(a,r):
    rgb=np.repeat(a[...,None],3,axis=-1)
    for mask,c in [(r['accessible'],[.32,.23,.69]),(r['wall'],[1,.49,.07]),(r['network']&~r['accessible'],[.1,1,1]),(r['region'],[0,1,0])]:
        rgb[mask]=rgb[mask]*.45+.55*np.array(c)
    return rgb
def save(fig,key):
    fig.tight_layout();fig.savefig(N/(key+'.png'),dpi=115);plt.close(fig)
def panels(m):
    key=m.key
    fig,ax=plt.subplots(3,5,figsize=(15,9.5))
    for j in [1,2,3]:
        a,loc=field(m,j) if j<3 else sample(m,1)
        path=f'{key}_{j}_' if j<3 else key+'_'
        suffix='' if j<3 else '_review'
        u=gray(a)
        ax[j-1,0].imshow(u,cmap='gray')
        ax[j-1,0].set_title(('Field '+str(j) if j<3 else 'Expert field')+'   Z '+str(loc['z']))
        ax[j-1,0].plot([12,112],[len(a)-18]*2,color='white',linewidth=3)
        ax[j-1,0].text(12,len(a)-28,f'{100*m.dx:.1f} µm',color='white',backgroundcolor='#20242e')
        for h,method in enumerate(methods,1):
            with np.load(N/(path+method+suffix+'.npz')) as r:
                ax[j-1,h].imshow(color(u,r))
                ax[j-1,h].set_title(method+f"   {r['labels'].max()} IDs")
    for x in ax.flat:x.axis('off')
    fig.suptitle(key+'    orange high support   /   purple frame path   /   cyan rejected cavity   /   green retained candidate')
    save(fig,key)
    fig,ax=plt.subplots(2,3,figsize=(12,7))
    cal=df('calibration');cal=cal[cal.key==key]
    ctrl=choices()[key]
    for k,g in cal[cal['mode']==ctrl['mode']].groupby('kind'):
        ax[0,0].plot(g.factor,g.score,'o-',label=k)
    ax[0,0].set_title('Calibration • '+ctrl['mode']);ax[0,0].legend()
    for i in [0,1,2]:
        a,_=field(m,i)
        ax[0,1].hist(a.ravel(),bins=100,density=True,histtype='step',label=['cal','A','B'][i])
    ax[0,1].set_yscale('log');ax[0,1].set_title('Native DN • log density');ax[0,1].legend()
    for d,name,x,y,title in [(ax[0,2],'sweep','factor','wall_pct','Material %'),(ax[1,0],'sweep','factor','lateral_pct','Frame-connected %'),(ax[1,1],'sweep','factor','raw_closed','Closed before radius guard'),(ax[1,2],'guard','guard_um','components','Retained vs guard in µm')]:
        g=df(name)
        for i,b in g[g.key==key].groupby('field'):
            b=b.sort_values(x);d.plot(b[x],b[y],'o-',label='AB'[i-1])
        d.legend();d.set_title(title);d.set_xlabel('Multiplier' if x=='factor' else 'µm')
    save(fig,key+'_sensitivity')
    fig,ax=plt.subplots(2,4,figsize=(13,7))
    for j in [1,2]:
        a,_=field(m,j)
        with np.load(N/f'{key}_{j}_Otsu.npz') as r:
            images=[r['transfer'],r['wall'],r['uncertain']]
        with np.load(N/f'{key}_{j}_Sobel.npz') as r,np.load(N/f'{key}_{j}_Canny.npz') as t:
            images.append(np.stack([r['edge'],t['edge'],t['edge']],-1).astype(float))
        for h,(im,title) in enumerate(zip(images,['Linear 1.60','Adapted material','Unresolved incl. open','Shared white • Canny cyan'])):
            ax[j-1,h].imshow(im,cmap='gray',vmin=0,vmax=1);ax[j-1,h].axis('off');ax[j-1,h].set_title(title)
    save(fig,key+'_masks')
    if m.Z==1:return
    fig,ax=plt.subplots(2,3,figsize=(12,8))
    for j in [1,2]:
        a,loc=field(m,j,224,13)
        with np.load(N/f'{key}_{j}_Otsu_3d.npz') as r:
            rgb=color(gray(a),r)
            rgb[r['partial']]=[1,.1,.75]
            for k in range(3):
                ax[j-1,k].imshow(np.take(rgb,a.shape[k]//2,k),aspect=m.dz/m.dx if k else 1)
                ax[j-1,k].axis('off');ax[j-1,k].set_title(['XY','XZ','YZ'][k]+f" • Z center {loc['z']}")
    fig.suptitle(key+'   3D Otsu • native spacing • violet includes unresolved paths')
    save(fig,key+'_3d')
if __name__=='__main__':
    for m in cat:panels(m);print(m.key)
    mark('panels_done',list(N.glob('*.png')))
