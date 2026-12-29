from mod_model import *
def metric(a,b,dx):
    x,y,v,f=overlap(a,b);sel=v>=.5
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import maximum_bipartite_matching
    graph=csr_matrix((v[sel],(x[sel],y[sel])),shape=(int(a.max())+1,int(b.max())+1))
    pairs=np.flatnonzero(maximum_bipartite_matching(graph,perm_type='column')>=0)
    n=len(np.unique(a))-1;p=len(np.unique(b))-1;t=len(pairs)
    i=((a>0)&(b>0)).sum();u=((a>0)|(b>0)).sum()
    return dict(ref=n,count=p,precision=ratio(t,p),recall=ratio(t,n),f1=ratio(2*t,p+n),iou=ratio(i,u),split=int((np.bincount(x[f>=.1])>=2).sum()),merge=int((np.bincount(y[f>=.1])>=2).sum()),err_count=ratio(abs(n-p),n),err_density=ratio(abs(n-p),n),err_occupancy=ratio(abs(int((a>0).sum())-int((b>0).sum())),(a>0).sum()),occupancy=(b>0).mean(),density=p*1e6/(b.size*dx*dx))
def baselines(st,m):
    for k in ['Otsu','Watershed']:
        q=classical0(st,m,k);yield k,q['labels']*q['body']
    for k,fn in [('Physical02',baseline),('Frozen',detect),('Repair',repaired)]:
        q=fn(st,m);yield k,(q['l'] if k=='Repair' else q['labels']*q['body'])
def save(p,r,d):
    np.savez_compressed(p/f'labels{r}.npz',**{k:d[k] for k in ['region','markers','instances','measured','state']},**d['loops'])
    d['objects'].to_csv(p/f'objects{r}.csv',index=False)
def execute(job):
    k,z=job;m=cat[k];st=stack(m,z)
    p=M/f'{k}_{z}';p.mkdir(exist_ok=True)
    if (p/'scores.csv').exists():return
    rows=[];trans=[]
    for r in [0,1,5,10]:
        a=nt(st,m,z,r);d=run0(a,m)
        if not r:
            ref={key:d[key] for key in ['region','instances','measured']}
        save(p,r,d)
        for key in ref:
            rows.append(dict(key=k,z=z,rate=r,method=key,route=d['pathway'],markers=d['seeds'],parents=d['parents'],supported=d['supported'],**metric(ref[key],d[key],m.dx)))
        if not r:
            previous={name:np.load(folder(k,z)/(name+'.npz'))['labels'] for name in ['Otsu','Watershed']}
            previous['Repair']=np.load(folder(k,z)/'full.npz')['labels']
            for name,path in [('Physical02',old/'provisional725'/k/f'z{z:04d}'),('Frozen',loc(k,z))]:
                previous[name]=np.load(path/'geometry.npz')['labels'].astype('i')*(np.array(Image.open(path/'mask.png'))==1)
        for name,l in (previous.items() if not r else baselines(a,m)):
            rows.append(dict(key=k,z=z,rate=r,method=name,**metric(previous[name],l,m.dx)))
        if job in focus and r in [0,5]:
            for name in ['filter','peaks']:
                q=run0(a,m,variant=name)
                rows.append(dict(key=k,z=z,rate=r,method=name,markers=q['seeds'],**metric(ref['measured'],q['measured'],m.dx)))
        del d
    crop=st[:,(m.Y-512)//2:(m.Y-512)//2+512,(m.X-512)//2:(m.X-512)//2+512].copy()
    base=run0(crop,m)['measured']
    for kind,a,_,s in stress(crop,m):
        if kind in ('low','high','median1'):continue
        x,y=align(base,run0(a,m,s)['measured'],kind)
        trans.append(dict(key=k,z=z,kind=kind,**metric(x,y,m.dx)))
    pd.DataFrame(trans).to_csv(p/'transforms.csv',index=False)
    pd.DataFrame(rows).to_csv(p/'scores.csv',index=False)
    print(k,z,[r['count'] for r in rows if r['method']=='measured'],flush=True)
if __name__=='__main__':
    freeze()
    with ProcessPoolExecutor(4) as pool:list(pool.map(execute,native_jobs))
    for f in ['scores','transforms']:
        pd.concat([pd.read_csv(M/f'{k}_{z}'/(f+'.csv')) for k,z in native_jobs]).to_csv(M/(f+'.csv'),index=False)
