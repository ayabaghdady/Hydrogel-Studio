"""Figures, exact clinical-free development checks, no parameter selection."""
from phys_full import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
def plots():
    d=pd.read_csv(R/'impulses.csv')
    full=d[d.method=='Persistent']
    fig,ax=plt.subplots(2,3,figsize=(15,8),layout='constrained')
    for axis,metric in zip(ax.ravel(),['count','total_area','mean_a','mean_b','mean_ellipse','mean_circularity']):
        for j,(k,g) in enumerate(full.groupby('key')):
            for branch,style in [('median3','-'),('unfiltered','--')]:
                u=g[g.branch==branch].sort_values('rate')
                axis.plot(u.psnr_input,100*u['err_'+metric],style,color=f'C{j}',marker='.',label=k if style=='-' else None)
        axis.axhline(10,color='black',linewidth=1)
        axis.set_yscale('symlog',linthresh=10);axis.set(xlabel='Input PSNR (dB)',ylabel='Absolute relative error (%)',title=metric)
        axis.invert_xaxis();axis.grid(alpha=.21)
    ax[0,0].legend(fontsize=7)
    fig.suptitle('Clean-reference stability   •   solid median 3×3   /   dashed unfiltered   /   10% limit')
    fig.savefig(R/'errors.png',dpi=145);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,5),layout='constrained')
    for k,g in full.groupby('key'):
        a=g[g.branch=='median3']
        axes[0].plot(a.rate,a.psnr_processed,'o-',label=k)
        axes[1].plot(a.rate,a.iou,'o-',label=k)
    for axis,title in zip(axes,['Median-filtered PSNR (dB)','Mask IoU vs clean']):
        axis.legend(fontsize=8);axis.grid(alpha=.25);axis.set(xlabel='Impulse rate (%)',title=title)
    fig.savefig(R/'noise.png',dpi=140);plt.close(fig)
    inv=pd.concat([pd.read_csv(x) for x in R.glob('*_stress.csv')])
    fig,axes=plt.subplots(1,2,figsize=(14,9),layout='constrained')
    for axis,col,title in zip(axes,['iou','dn'],['Aligned IoU','Relative count change']):
        q=inv.pivot(index='tag',columns='kind',values=col)
        axis.imshow(q,aspect='auto',vmin=0,vmax=1,cmap='viridis' if col=='iou' else 'magma')
        axis.set_xticks(range(len(q.columns)),q.columns,rotation=35,ha='right');axis.set_yticks(range(len(q)),q.index,fontsize=8)
        for i,j in np.ndindex(q.shape):axis.text(j,i,f'{q.iloc[i,j]:.2f}',ha='center',va='center',color='black' if q.iloc[i,j]>.66 else 'white',fontsize=8)
        axis.set_title(title+' • clean reference')
    fig.savefig(R/'stress.png',dpi=135);plt.close(fig)
    # Highlight the two smallest scale-persistent examples, with an unstable control.
    m=cat['C3_AF555'];z=217;tag='C3_AF555_217_dev'
    ev=pd.read_csv(R/(tag+'_evidence.csv'))
    data=np.load(R/(tag+'.npz'));l=data['labels'];st=stack(m,z)
    cases=pd.concat([ev[ev.stable].nsmallest(2,'pixels'),ev[~ev.stable].nlargest(1,'pixels')])
    fig,axes=plt.subplots(3,4,figsize=(11,9),layout='constrained')
    for i,r in enumerate(cases.itertuples()):
        y,x=np.rint(nd.center_of_mass(l==r.id)).astype(int)
        x=int(np.clip(x,72,m.X-72));y=int(np.clip(y,72,m.Y-72));sl=np.s_[y-72:y+72,x-72:x+72]
        for j,a in enumerate([*st,st[1]]):
            axes[i,j].imshow(a[sl],cmap='gray',vmin=0,vmax=np.percentile(st[:,sl[0],sl[1]],99.9))
            if j==3:axes[i,j].contour((l[sl]==r.id).astype(float),levels=[.5],colors='#ffce43')
            axes[i,j].set_xticks([]);axes[i,j].set_yticks([])
            if i==0:axes[i,j].set_title(['Z216','Z217','Z218','Z217 • outline'][j])
        axes[i,0].set_ylabel(f'ID {r.id}   {r.pixels} px\n'+('persistent' if r.stable else 'unresolved'))
    fig.savefig(R/'small.png',dpi=125);plt.close(fig)
    for f in ['synthetic','classical_stability']:
        a=pd.read_csv(R/(f+'.csv'))
        a.groupby('method')[['iou','dice','bf','detector_bf','instance_f1']].agg(['mean','std','min']).to_csv(R/(f+'_stats.csv'))
if __name__=='__main__':plots()
