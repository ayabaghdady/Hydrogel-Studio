from studio.refinement import *
from studio.production import unpack
from eval_metrics import assign
from matplotlib.figure import Figure
def depth():
    k='C3_AF555';m=cat[k];p=D/k
    rows=[];fig=Figure(figsize=(14,9),layout='constrained');axes=fig.subplots(2,3)
    for z in range(350,382):
        with np.load(p/f'section{z}.npz') as f:state=unpack(f,'state')
        with np.load(p/f'in{z}.npz') as f:a=f['raw']
        r=dict(z=z,mean=a.mean(),p95=np.percentile(a,95),enclosed=np.isin(state,[1,2]).mean(),open=(state==3).mean(),measured=(state==1).mean())
        if z>350:
            lost=(prev==1)&(state!=1);r.update(lost=lost.mean(),to_open=(lost&(state==3)).mean(),to_material=(lost&(state==0)).mean(),to_unresolved=(lost&(state==2)).mean())
        prev=state
        if z in (358,359,360,362,365,374):
            b=np.stack([np.load(p/f'in{j}.npz')['clean'] for j in range(z-1,z+2)])
            cc,op,v,path,t=region(b,m,mode='raw')
            for factor in [.98,1,1.02]:
                l,_,open0=label(v<=t*factor);r[str(factor)]=(l>0).mean()
            if z<=360:
                ax=axes[0,z-358];ax.imshow(a,cmap='gray',vmax=3000);ax.contour(state==1,[.5],colors='lime',linewidths=.5);ax.axis('off');ax.set_title(f'Z{z} | measured {r["measured"]:.2%}')
        rows.append(r)
    df=pd.DataFrame(rows);df.to_csv(Q/'depth.csv',index=False)
    for ax,keys in zip(axes[1],[['enclosed','measured','open'],['p95','mean'],['0.98','1','1.02']]):
        for key in keys:ax.plot(df.z,df[key],'.-',label=key)
        ax.legend();ax.set_xlabel('Z index')
    fig.savefig(Q/'depth.png')
def noise():
    rows=[]
    for k,z in zip(cat,[0,0,124,104,245]):
        m=cat[k];a=stack(m,z)
        with np.load(D/k/f'section{z}.npz') as f:base=unpack(f,'instances')*(unpack(f,'state')==1)
        for seed in [202000,202001]:
            d=run0(noisy(a,m,10,seed),m);l=d['measured']
            x,y,iou,frac=overlap(base,l);pairs=assign(x,y,iou,.5)
            for status,u,v,hits in [('extra',l,base,[j for i,j in pairs]),('missing',base,l,[i for i,j in pairs])]:
                for i in np.setdiff1d(np.unique(u[u>0]),hits):
                    yy,xx=np.where(u==i);touch=v[yy,xx]
                    rows.append(dict(key=k,z=z,seed=seed,status=status,id=i,x=xx.mean(),y=yy.mean(),area_um2=len(xx)*m.dx**2,overlap=(touch>0).mean(),partners=len(np.unique(touch[touch>0]))))
    pd.DataFrame(rows).to_csv(Q/'noise_events.csv',index=False)
if __name__=='__main__':depth();noise()
