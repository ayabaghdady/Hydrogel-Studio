from studio.recovery import *
import final_hold as sim
from mod_native import metric
from sparse_review_policy import sparse
from matplotlib.figure import Figure
def lockfile(tag,paths):
    f=P/(tag+'.json')
    d={str(p):hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in paths}
    if not f.exists():f.write_text(json.dumps(d,indent=2))
    assert json.loads(f.read_text())==d
def evaluate(job):
    j,kind=job
    k=fields[j]['key'];m=cat[k];tag=kind+k
    f=P/(tag+'.csv')
    if f.exists():return pd.read_csv(f)
    if kind=='sim':
        sim.policy['seed']=1065928
        st,truth,*_,z=sim.simulate(j,1)
    else:
        z=[0,0,89,61,181][j]
        st=stack(m,z)
        if kind=='native':st=st[:,256:768,256:768].copy()
    rows=[];refs={}
    fig=Figure(figsize=(15,8),layout='constrained');axes=fig.subplots(2,4)
    for rate in ([0,10] if kind=='field' else [0,1,5,10,20,30,50]):
        seed=191723+j*100+rate
        a=noisy(st,m,rate,seed);b=filtered(a,m,'auto')
        d=run0(b,m,mode='raw')
        c,h=recover(b,m,d)
        w=classical0(b,m,'Watershed')
        labels={'Modular':d['measured'],'Watershed':w['labels']*w['body'],'Classical':c['measured'],'Learned':h['measured']}
        for method,l in labels.items():
            if not rate:refs[method]=truth if kind=='sim' else l
            ref=refs[method]
            rec=dict(key=k,z=z,kind=kind,method=method,rate=rate,seed=seed,input_db=db(st,a,m),db=db(st,b,m))
            row,_,pairs=compare_one(ref,l,measure(ref,m.dx),measure(l,m.dx),core.surface(l>0),core.surface(ref>0),m,rec,[])
            if method=='Modular':matched={x for x,y in pairs};fp=row['fp']
            if kind=='sim':
                row.update(recovered=len({x for x,y in pairs}-matched),lost=len(matched-{x for x,y in pairs}),delta_fp=row['fp']-fp)
            rows.append(row)
        if rate in [0,10]:
            raw=a[len(a)//2]
            ax=axes[int(rate>0)]
            for u,name in zip(ax,['Input','Modular','Classical','Learned']):
                u.imshow(raw,cmap='gray',vmin=np.percentile(raw,10),vmax=np.percentile(raw,90))
                if name!='Input':
                    u.contour(labels[name]>0,[.5],colors='#36e7cf',linewidths=.65)
                    if name!='Modular':u.contour((labels[name]>0)&(labels['Modular']==0),[.5],colors='orange',linewidths=.8)
                u.set_title(f'{rate}%   {name}   '+(str(np.unique(labels[name]).size-1) if name!='Input' else k));u.axis('off')
            np.savez_compressed(P/f'{tag}_{rate}.npz',raw=raw,**labels,declined=h['declined'],**({'truth':truth} if kind=='sim' else {}))
    fig.suptitle('Measured contours in teal   /   additions vs Modular in orange')
    fig.savefig(P/(tag+'.jpg'),dpi=135)
    out=pd.DataFrame(rows);out.to_csv(f,index=False);print(tag,flush=True)
    return out
if __name__=='__main__':
    lockfile('freeze2',['studio/recovery.py','studio/recovery_eval.py',P/'weights.npy'])
    audits=[]
    for f in Path('data/annotations').glob('*_review_*.json'):
        c,l,_=sparse(f)
        audits.append(dict(file=f.name,unreviewed=(c==0).sum(),interior=(c==1).sum(),zero_id=((c==1)&(l==0)).sum(),material=(c==2).sum(),exterior=(c==3).sum(),uncertain=(c==4).sum()))
    pd.DataFrame(audits).to_csv(P/'audit.csv',index=False)
    with ProcessPoolExecutor(2) as pool:
        out=pd.concat(pool.map(evaluate,[(j,k) for k in ['sim','native','field'] for j in range(5)]))
    out.to_csv(P/'planar.csv',index=False)
