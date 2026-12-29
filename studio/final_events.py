"""Paired error attribution, no reference in candidate generation."""
from studio.final_verify import *
from studio.targeted import archived
from eval_metrics import assign
from matplotlib.figure import Figure
def events():
    k='C3_AF555';m=cat[k];rows=[];matches=[]
    fig=Figure(figsize=(15,10),layout='constrained');axs=fig.subplots(2,3)
    for row,z in enumerate([245,359]):
        st=stack(m,z,2);base=archived(z)
        table=pd.read_csv(OUT/f'targeted_review/full{k}_{z}.csv')
        for col,seed in enumerate([0,202000,202001]):
            a=st.copy()
            if seed:
                a[1:4]=noisy(st[1:4],m,10,seed)
                a[[0,4]]=noisy(st[[0,4]],m,10,seed+100)
            h=filtered(a,m,'auto')
            b=h[1:4];d=run0(b,m,mode='raw');l=d['measured']
            x,y,v,f=overlap(base,l);pairs=assign(x,y,v,.5)
            n,p=[len(np.unique(u[u>0])) for u in (base,l)]
            t=table[(table.seed==seed)&(table.method=='Modular')].iloc[0]
            assert np.isclose(2*len(pairs)/(n+p),t.f1)
            for tag,u,w,ids in [('lost',base,l,[i for i,j in pairs]),('extra',l,base,[j for i,j in pairs])]:
                for i in np.setdiff1d(np.unique(u[u>0]),ids):
                    mask=u==i;hit=w[mask];yy,xx=np.where(mask)
                    rows.append(dict(z=z,seed=seed,kind=tag,id=i,area=mask.sum()*m.dx**2,overlap=(hit>0).mean(),partners=len(np.unique(hit[hit>0])),x=xx.mean(),y=yy.mean()))
            # Compare the same strict current-image proposal with isolated and stack-context neighbors.
            _,op,v0,_,th=region(b,m,mode='raw')
            c,sz,_=label(v0<=th-1.4826*np.median(abs(v0-np.median(v0))))
            mid=blur(b[1].astype('f'),2*sampling(m)[1])
            flank=[run0(h[j:j+3],m,mode='raw')['measured'] for j in (0,2)]
            iso=[region(b[j:j+1],m,mode='raw')[0] for j in (0,2)]
            mask=np.zeros_like(op)
            for i,sl in enumerate(nd.find_objects(c),1):
                if not sl:continue
                q=c[sl]==i
                if not op[sl][q].all():continue
                if core_distance(np.pad(q,1),m.dx).max()<sampling(m)[2]:continue
                rim=core.surface(np.pad(q,1))[1:-1,1:-1]
                rise=np.median(mid[sl][rim])-np.median(mid[sl][q])
                if rise<=0:continue
                scores=[]
                for side in flank+iso:
                    hits=np.bincount(side[sl][q])
                    if len(hits)<2:scores.append(0);continue
                    j=1+hits[1:].argmax()
                    scores.append(hits[j]/(np.sum(side==j)+q.sum()-hits[j]))
                if min(scores[:2])>=.5:
                    mask[sl][q]=True
                    matches.append(dict(z=z,seed=seed,px=q.sum(),rise=rise,left=scores[0],right=scores[1],isolated_left=scores[2],isolated_right=scores[3]))
            ax=axs[row,col];ax.imshow(st[2],cmap='gray',vmax=1800)
            ax.contour(l>0,[.5],colors='cyan',linewidths=.6)
            if mask.any():ax.contour(mask,[.5],colors='orange',linewidths=1)
            for r in rows:
                if r['z']==z and r['seed']==seed:ax.scatter(r['x'],r['y'],s=95,facecolors='none',edgecolors='red' if r['kind']=='extra' else 'lime')
            ax.set_title(f'Z{z} | seed {seed} | {len(pairs)} matches / {p} detections');ax.axis('off')
    fig.suptitle('Cyan measured | orange uncertain | red extra | green lost | seed 0 clean')
    fig.savefig(V/'events.png')
    t=pd.DataFrame(rows);t.to_csv(V/'events.csv',index=False)
    print(t.groupby(['z','seed','kind']).area.agg(['size','min','max','sum']))
    print(pd.DataFrame(matches));pd.DataFrame(matches).to_csv(V/'flanks.csv',index=False)
if __name__=='__main__':events()
