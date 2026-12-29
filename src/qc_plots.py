"""Read-only view of completed numerical experiments."""
from qc_summary import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
from IPython.display import display,Image
def save(f,name):
    f.savefig(Q/(name+'.png'),dpi=120,bbox_inches='tight')
    plt.close(f)
def fieldplots():
    fits=pd.read_csv(Q/'ellipses.csv')
    for key in pd.read_csv(Q/'calibration.csv').key:
        f,axes=plt.subplots(2,5,figsize=(17,7.5),layout='constrained')
        f.suptitle(key+'    /    white native • cyan proposed barrier • gold enclosed • magenta ellipse • red threshold-sensitive')
        for row,split in enumerate(['test1','test2']):
            d=Q/key/split
            loc=pd.read_csv(d/'native.csv').iloc[0]
            with np.load(d/'masks.npz') as data:
                a=data['raw']
                lo,hi=np.percentile(a,[.5,99.5])
                im=np.clip((a.astype('f')-lo)/max(1,hi-lo),0,1)
                axes[row,0].imshow(im,cmap='gray')
                axes[row,0].set_title(f'{split}  Z{loc.z}  ({loc.x}, {loc.y})')
                for j,method in enumerate(methods,1):
                    b=axes[row,j];rgb=np.repeat(im[...,None],3,axis=-1)*.7
                    rgb[data[method+'wall']]=[0,.73,.77]
                    rgb[data[method+'region']]=[1,.74,.12]
                    rgb[data[method+'_high']^data[method+'_low']]=[.99,.23,.09]
                    b.imshow(rgb)
                    sub=fits[(fits.key==key)&(fits.split==split)&(fits.method==method)&(fits.case=='bilateral')]
                    for r in sub[sub.fit=='diagnostic'].itertuples():
                        b.add_patch(Ellipse((r.cx,r.cy),2*r.a_px,2*r.b_px,angle=r.theta_deg,ec='#f251e3',fill=False,lw=1))
                    b.set_title(method+'   •   '+str(len(sub))+' IDs')
                for b in axes[row]:b.axis('off')
        save(f,key)
        f,axes=plt.subplots(4,5,figsize=(15,12),layout='constrained')
        with np.load(Q/key/'test1/masks.npz') as data:
            a=data['raw']; lo,hi=np.percentile(a,[.5,99.5])
            im=np.clip((a.astype('f')-lo)/max(1,hi-lo),0,1)
            for i,method in enumerate(methods):
                for j,kind in enumerate(C['filters']):
                    rgb=np.repeat(im[...,None],3,axis=-1)
                    rgb[data[method+'_'+kind]]=[1,.72,.08]
                    b=axes[i,j];b.imshow(rgb);b.set_xticks([]);b.set_yticks([])
                    if not i:b.set_title(kind)
                    if not j:b.set_ylabel(method)
        f.suptitle(key+'    /    test1    •    candidate enclosures by prefilter')
        save(f,key+'_filters')
def curves():
    df=pd.read_csv(Q/'impulse.csv')
    for key,a in df.groupby('key'):
        f,axes=plt.subplots(2,4,figsize=(15,7),layout='constrained',sharex=True)
        for j,m in enumerate(methods):
            for i,col in enumerate(['error_count','error_area_px2']):
                b=axes[i,j];n=0
                for kind,c in zip(['raw','bilateral','median'],['#b74329','#027b83','#6345a7']):
                    sub=a[(a.method==m)&(a.kind==kind)&(a.rate>0)]
                    for seed,g in sub.groupby('seed'):
                        n+=g[col].notna().sum()
                        b.plot(g.input_psnr,g[col],marker='o',ms=3,color=c,alpha=.8,ls='-' if seed==42 else '--',label=kind if seed==42 else None)
                b.set_yscale('symlog',linthresh=10)
                b.axhline(10,color='black',lw=1,ls=':')
                if n==0:b.text(.5,.32,'Undefined reference',ha='center',transform=b.transAxes)
                if i==0:b.set_title(m)
                if i==1:b.set_xlabel('Input PSNR (dB)')
                if not j:b.set_ylabel(['Count error (%)','Total area error (%)'][i])
        axes[0,0].legend(fontsize=8)
        f.suptitle(key+'   /   '+('known reference error' if key.startswith('phantom') else 'clean-reference drift')+'   •   dotted 10% limit, solid seed 42, dashed seed 43')
        save(f,key+'_psnr')
if __name__=='__main__':fieldplots();curves()
