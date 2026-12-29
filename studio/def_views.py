from studio.def_cover import *
from matplotlib.figure import Figure
def render():
    for g,h in [('unseen',9),('native',-1)]:
        fig=Figure(figsize=(26,13),layout='constrained')
        axs=fig.subplots(5,11)
        for j,k in enumerate(cat):
            sub=f'{g}_{k}_{h}'
            a,gt=get_case(j,h)
            a=a[len(a)//2]
            others=dict(np.load(S/'comparison'/sub/'auto_0_0.npz'))
            if h<0:
                base=dict(np.load(B/sub/'auto_0.npz'))
                base.update(dict(np.load(S/('contrast' if j<2 else 'af')/sub/'auto_0_0.npz')))
            else:base=dict(np.load(S/'accept'/sub/'auto_0_0.npz'))
            all0=dict(Modular=base['Modular'],**others)
            candidate='Contrast' if j<2 else 'Seam'
            all0[candidate]=base[candidate]
            ax=axs[j,0];ax.imshow(display_img(a),cmap='gray');ax.set_title(k+(' Z'+str(Z[j]) if h<0 else ' scene 9'));ax.axis('off')
            for ax,(method,l) in zip(axs[j,1:],all0.items()):
                if h<0:
                    im=cv2.cvtColor(display_img(a),cv2.COLOR_GRAY2RGB)
                    rim=cv2.dilate(core.surface(l>0).astype('B'),np.ones((5,5),'B'))>0
                    im[l>0]=(im[l>0]*.6+np.array([10,90,66])).astype('B')
                    im[rim]=(255,190,20)
                else:im=overlay(a,l,gt)[:,:,::-1]
                ax.imshow(im);ax.axis('off');ax.set_title(f'{method}  ·  {np.unique(l[l>0]).size}')
        fig.suptitle('Clean native fields | provisional measured masks, no independent truth' if h<0 else 'Synthetic | green matched, magenta unmatched, red missed, white truth boundary',fontsize=20)
        fig.savefig(F/(g+'_views.png'),dpi=140)
if __name__=='__main__':render()
