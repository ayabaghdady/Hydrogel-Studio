from studio.recovery_eval import lockfile,P,cat,np,pd,Figure,ProcessPoolExecutor
from studio.voltest import synth,calc,ratio,run,nd,surface
from studio.backend import read,psnr,OUT
from studio.slabs import analyze
def sample(m,z,depth,width):
    x=(m.X-width)//2;y=(m.Y-width)//2;start=z-depth//2
    return np.stack([read(m.key,j)[y:y+width,x:x+width].copy() for j in range(start,start+depth)]),(start,y,x)
def case(job):
    k,z,kind=job;m=cat[k];s=np.array([m.dz,m.dy,m.dx])
    tag=kind+'_'+k;f=P/(tag+'.csv')
    if f.exists():return pd.read_csv(f)
    depth,width={'wide':(33,192),'fresh':(23,128),'phantom':(23,128),'trace':(17,96)}[kind]
    a,origin=sample(m,z,depth,width)
    if kind=='phantom':
        a,gt,ch=synth(a,s,99000+z);por=((gt>0)|ch).mean()
        np.savez_compressed(P/(tag+'_truth.npz'),labels=gt,open=ch)
    fig=Figure(figsize=(13,8),layout='constrained');axes=fig.subplots(3,4)
    refs={};rows=[]
    for rate in ([0,5,10] if kind=='wide' else [0,1,5,10,20,30,50]):
        seed=(76100+list(cat).index(k)*1000 if kind=='trace' else 510201+z*100+100000*(kind=='phantom'))+rate
        u=np.random.default_rng(seed).random(a.shape)
        b=np.where(u<rate/200,0,np.where(u<rate/100,m.peak,a)).astype('uint16')
        for mode in ['blind','median','shield','none']:
            d=run(b,s,m.peak) if mode=='blind' else analyze(b,s,m.peak,mode=mode,origin=origin,shape=(m.Z,m.Y,m.X))
            l=d['labels'];void=~d['material'];inside=void&~d['open']
            if not rate:
                refs[mode]=(gt,por) if kind=='phantom' else (l,void.mean())
            if mode=='shield' and rate in (0,5,10):
                whole=analyze(b,s,m.peak,step=len(b))
                assert all(np.array_equal(whole[key],d[key]) for key in ['processed','open','labels','markers','unresolved','networks'])
                np.savez_compressed(P/f'{tag}_{rate}.npz',raw=b,spacing=s,origin=origin,**{q:d[q] for q in ['labels','networks','flags','markers','unresolved','material']})
                d['table'].to_csv(P/f'{tag}_{rate}_objects.csv',index=False)
                ax=axes[[0,5,10].index(rate)]
                for w,name,v in zip(ax,['Signal','Open reachability','Enclosed projection','Labels projection'],[b[depth//2],d['open'][depth//2],inside.max(0),l.max(0)]):
                    w.imshow(v,cmap='gray' if name=='Signal' else 'viridis');w.set_title(f'{rate}%   {name}');w.axis('off')
            ref,p=refs[mode]
            r=calc(ref,l,s)
            rows.append(dict(key=k,z=z,kind=kind,mode=mode,rate=rate,seed=seed,input_db=psnr(a,b,m.peak),db=psnr(a,d['processed'],m.peak),
                void=int(void.sum()),holes=nd.label(nd.binary_fill_holes(void)&~void)[1],axial_contacts=int((inside[1:]&inside[:-1]).sum()),components=nd.label(void)[1],
                open_vox=int(d['open'].sum()),enclosed_vox=int(inside.sum()),eligible_vox=int((l>0).sum()),markers=int(d['markers'].max()),surface=surface(l>0,s),seams=d['summary'].get('seam_unions'),
                porosity=void.mean(),porosity_error=ratio(abs(void.mean()-p),p),**r))
    fig.suptitle(tag+'   |   Native XYZ sampling');fig.savefig(P/(tag+'.png'))
    out=pd.DataFrame(rows);out.to_csv(f,index=False);print(tag,flush=True)
    return out
if __name__=='__main__':
    lockfile('freeze3',['studio/slabs.py','studio/slab_eval.py'])
    jobs=[(k,z if kind in ('trace','wide') else h,kind) for kind in ['trace','wide','fresh','phantom'] for k,z,h in [('C2_AF555',112,89),('C2bis_AF555',82,61),('C3_AF555',217,181)]]
    with ProcessPoolExecutor(2) as pool:a=pd.concat(pool.map(case,jobs))
    a.to_csv(P/'spatial.csv',index=False)
