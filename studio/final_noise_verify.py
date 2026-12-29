from studio.final_verify import *
import final_hold as sim
from eval_metrics import assign
from matplotlib.figure import Figure
def sha(x):return hashlib.sha256(x.tobytes()).hexdigest()
def audit():
    prior=pd.read_csv(OUT/'targeted_review/metrics.csv')
    g=prior.groupby(['key','native','mode','seed'])
    assert g.size().eq(2).all() and g[['input_db','db']].nunique().eq(1).all().all()
    sim.policy['seed']=541490;rows=[]
    fig=Figure(figsize=(15,12),layout='constrained');axes=fig.subplots(7,5)
    for j,k in enumerate(cat):
        m=cat[k];a,gt,*_=sim.simulate(j,1);i=len(a)//2
        with np.load(OUT/f'submission/case_False_{k}.npz') as prev:
            assert np.array_equal(gt,prev['truth']) and np.array_equal(a[i],prev['raw'])
        for index,r in enumerate([0,1,5,10,20,30,50]):
            seed=671000+100*j+r
            b=noisy(a,m,r,seed);before=sha(b)
            assert np.array_equal(b,noisy(a,m,r,seed))
            for mode in ('auto','raw'):
                st=filtered(b.copy(),m,mode)
                l=run0(st,m,mode='raw')['measured']
                h=prior[(prior.key==k)&(~prior.native)&(prior.seed==seed)&(prior.method=='Modular')&(prior['mode']==mode)].iloc[0]
                x,y,v,_=overlap(gt,l);tp=len(assign(x,y,v,.5))
                def ps(t):
                    e=np.linalg.norm((a[i].astype('d')-t[i]).ravel())/np.sqrt(a[i].size)
                    return 20*np.log10(m.peak/e) if e else np.inf
                assert sha(b)==before and np.allclose([tp,np.count_nonzero(l),ps(b),ps(st)],[h.tp,h.total_area/m.dx**2,h.input_db,h.db])
                assert np.isclose(((gt>0)&(l>0)).sum()/((gt>0)|(l>0)).sum(),h.iou)
                if not r and mode=='auto':clean0=l.copy()
                rows.append(dict(key=k,mode=mode,seed=seed,rate=r,peak=m.peak,selected=round(a[i].size*r/100),changed=np.sum(a[i]!=b[i]),input_db=ps(b),filtered_db=ps(st),tp=tp,fp=h.fp,fn=h.fn,mask_difference=np.sum((l>0)!=(clean0>0)),noisy_hash=before,filtered_hash=sha(st),label_hash=sha(l)))
                if j==1:
                    if mode=='auto':images=[a[i],b[i],st[i],l>0]
                    else:
                        images.append(l>0)
                        for ax,u,title in zip(axes[index],images,['Original','Impulse','Auto','Auto mask','Raw mask']):
                            lo,hi=(0,1) if u.dtype==bool else np.percentile(a[i],[1,99])
                            ax.imshow(u,cmap='gray',vmin=lo,vmax=hi);ax.axis('off');ax.set_title(f'{r}% {title}')
    fig.savefig(V/'noise.png')
    t=pd.DataFrame(rows);t.to_csv(V/'noise.csv',index=False)
    print(t.query("mode=='auto'").groupby('rate')[['changed','input_db','filtered_db','mask_difference','tp','fp','fn']].mean())
if __name__=='__main__':audit()
