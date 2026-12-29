"""Visual diagnostics and additional unranked full-plane contrast controls."""
from v4_images import *
import phase1_v3 as v
def diagnostics():
    rows=[]
    m=cat[-1];p=params[m.key]
    for j in [1,2]:
        z=sample(m,j)[1]['z']
        with v.czifile.CziFile(str(e.root/m.source)) as c:a=v.read(c,m,z)
        fig,ax=plt.subplots(1,5,figsize=(18,4))
        ax[0].imshow(norm(a),cmap='gray');ax[0].set_title('Config 3 • Z '+str(z))
        for i,method in enumerate(methods,1):
            r=segment(a,p,method,factor=1,log=True)
            d,_=measure(r,p['dx'],True)
            rows.append(dict(z=z,method=method,**d))
            im=np.repeat(norm(a)[...,None],3,axis=-1)
            im[r['wall']]=[1,.52,.15];im[r['region']]=[0,1,1]
            ax[i].imshow(im);ax[i].set_title(method+'   '+str(d['count']))
        for u in ax:u.axis('off')
        fig.tight_layout();fig.savefig(R/f'C3_{z}.png');plt.close(fig)
        table('plane_controls',rows)
        print(z)
def chart():
    g=pd.read_csv(R/'extended.csv')
    h=pd.read_csv(R/'evaluation.csv')
    d=pd.read_csv(R/'impulse.csv')
    fig,ax=plt.subplots(1,3,figsize=(16,4))
    ax[0].plot(g.groupby('factor').loss.mean(),'o-')
    ax[0].set(xlabel='Otsu multiplier',ylabel='Calibration loss',title='Open and closed controls')
    h.groupby(['dim','version']).size_bias_pct.mean().unstack().plot.bar(ax=ax[1])
    ax[1].set(xlabel='Dimensions',ylabel='Signed size bias (%)',title='Rotated synthetic shells')
    for k,b in d[(d.reference=='synthetic')&(d.rate>0)].groupby('kind'):
        u=b.groupby('rate')[['input_psnr','error_area_px2']].mean()
        ax[2].plot(u.input_psnr,u.error_area_px2,'o-',label=k)
    ax[2].axhline(10,ls=':',color='k');ax[2].legend()
    ax[2].set(xlabel='Mean input PSNR (dB)',ylabel='Mean absolute area error (%)',title='Synthetic impulse experiment')
    fig.tight_layout();fig.savefig(R/'diagnostic.png');plt.close(fig)
    fig,ax=plt.subplots(3,5,figsize=(13,7))
    from v4_challenge import shell
    for i,mode in enumerate(['base','shade','open']):
        a,t,sp=shell(P,1.45,2,mode)
        ax[i,0].imshow(a,cmap='gray');ax[i,0].set_title(mode)
        for j,m in enumerate(methods,1):
            r=segment(a,P,m,factor=locked()[m])
            ax[i,j].imshow(r['labels'],vmin=0,vmax=2,cmap='viridis')
            if t.any():ax[i,j].contour(t>0,levels=[.5],colors='white',linewidths=.6)
            ax[i,j].set_title(m)
    for u in ax.flat:u.axis('off')
    fig.tight_layout();fig.savefig(R/'failure.png');plt.close(fig)
if __name__=='__main__':chart();diagnostics()
