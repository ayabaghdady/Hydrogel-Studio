from p3_index import *
def small():
    k='C3_AF555';m=cat[k];p=loc(k,217)
    a=stack(m,217);lab=np.load(p/'geometry.npz')['labels']
    e=pd.read_csv(p/'evidence.csv').set_index('id')
    fig,ax=plt.subplots(3,4,figsize=(14,11),layout='constrained')
    for j,i in enumerate([107,132,182]):
        y,x=np.where(lab==i);w=round(4*params[k]['width_um']/m.dx)
        u,v=int(y.mean()),int(x.mean())
        s=np.s_[max(0,u-w):u+w,max(0,v-w):v+w]
        region=a[(slice(None),)+s]
        hi=np.percentile(region,99.9)
        for t in range(4):
            q=ax[j,t];q.imshow(region[t if t<3 else 1],vmin=0,vmax=hi,cmap='gray')
            q.axis('off');q.set_title(f'ID {i}  Z{216+t}' if t<3 else 'Unresolved | no separate core')
            if t==3:q.contour(lab[s]==i,levels=[.5],colors='#ff8d13',linewidths=1)
            q.plot([2,2+2/m.dx],[4,4],lw=2,color='cyan')
        assert not e.loc[i,'stable']
    fig.suptitle('Config 3  /  bars 2 µm  /  shared display range within each row')
    fig.savefig(R/'small.png',dpi=145)
    a=pd.read_csv(R/'paired_edges.csv')
    a.groupby(['key','prior','method']).within_sigma.agg(['mean','median','size']).to_csv(R/'edge_summary.csv')
if __name__=='__main__':small()
