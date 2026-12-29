"""One-to-one object matching and separate stability/accuracy references."""
from eval_cases import *
from scipy.optimize import linear_sum_assignment
def ratio(a,b):return a/b if b else np.nan
def measure(a,dx):
    out,t=summary(a,dx)
    if len(t):
        t=t.set_index('id')
        t['eccentricity']=np.sqrt((1-(t.b/t.a)**2).clip(0,1))
    for k in ['radial_rms','eccentricity']:out['mean_'+k]=t[k].mean() if len(t) else np.nan
    return out,t
def overlap(a,b):
    na=np.bincount(a.ravel());nb=np.bincount(b.ravel())
    valid=(a>0)&(b>0)
    codes,num=np.unique(a[valid].astype('int64')*len(nb)+b[valid],return_counts=True)
    x,y=np.divmod(codes,len(nb))
    return x,y,num/(na[x]+nb[y]-num),num/np.minimum(na[x],nb[y])
def assign(x,y,iou,cut):
    use=iou>=cut
    if not use.any():return []
    X,i=np.unique(x[use],return_inverse=True);Y,j=np.unique(y[use],return_inverse=True)
    score=np.zeros((len(X),len(Y)))
    score[i,j]=min(score.shape)+1+iou[use]
    r,c=linear_sum_assignment(score,maximize=True)
    return [(int(X[u]),int(Y[v])) for u,v in zip(r,c) if score[u,v]>0]
def boundary_score(a,b,m):
    if not (a.any() or b.any()):return np.nan
    return boundary(a,b,m.dx,params[m.key]['sigma'])[2]
def compare_one(a,b,orig,now,edge,refedge,m,h,shapes):
    aa=a>0;bb=b>0
    x,y,iou,frac=overlap(a,b);n=orig[0]['count'];p=now[0]['count']
    inter=(aa&bb).sum()
    row=dict(**h,iou=ratio(inter,(aa|bb).sum()),dice=ratio(2*inter,aa.sum()+bb.sum()),boundary_f1=boundary_score(core.surface(aa),core.surface(bb),m),detector_f1=boundary_score(refedge,edge,m))
    strong=frac>=.1
    row.update(splits=int((np.bincount(x[strong])>=2).sum()),merges=int((np.bincount(y[strong])>=2).sum()))
    for t in [.3,.7,.5]:
        pairs=assign(x,y,iou,t);tp=len(pairs)
        suffix='' if t==.5 else str(round(t*100))
        for k,v in dict(tp=tp,fp=p-tp,fn=n-tp,precision=ratio(tp,p),recall=ratio(tp,n),f1=ratio(2*tp,p+n)).items():row[k+suffix]=v
    for k,v0 in orig[0].items():
        v=now[0][k]
        row['ref_'+k]=v0;row[k]=v;row['err_'+k]=ratio(abs(v-v0),abs(v0))
    detail=[]
    for i,j in pairs:
        u=orig[1].loc[i];v=now[1].loc[j]
        item=dict(**h,ref_id=i,pred_id=j,center_um=np.hypot(u.x_um-v.x_um,u.y_um-v.y_um),angle_deg=abs((u.angle_deg-v.angle_deg+90)%180-90))
        for k in ['area','perimeter','a','b','ellipse','aspect','circularity','eccentricity','radial_rms']:
            item['err_'+k]=ratio(abs(v[k]-u[k]),abs(u[k]))
        detail.append(item)
    return row,detail,pairs
def load(a,k):
    l=a[k];edge=np.unpackbits(a[k+'_edge']).reshape(l.shape).astype(bool) if k in alg[:2] else core.surface(l>0)
    return l,edge
def score(job):
    path=directory(job);j,i=job
    m=cat[fields[j]['key']]
    if (path/'scores.csv').exists():return
    import time
    for _ in range(240):
        if (path/'median50.npz').exists():break
        time.sleep(3)
    rows=[];details=[];hits=[]
    with np.load(path/'case.npz') as data:
        gt=data['truth'];partial=data['partial'];ext=data['exterior'];shapes=data['shapes'];z=int(data['z'])
    if i<0:
        ref=measure(gt,m.dx)
        assert ref[0]['count']==9
        ref[1].assign(shape=shapes).to_csv(path/'truth_geometry.csv')
        Image.fromarray((gt>0).astype('B')*255).save(path/'binary.png')
        Image.fromarray(gt.astype('B')).save(path/'instances.png')
    with np.load(path/'raw0.npz') as f:clean={k:load(f,k) for k in alg}
    base={k:measure(l,m.dx) for k,(l,_) in clean.items()}
    for mode in ['raw','median']:
        for rate in rates:
            with np.load(path/f'{mode}{rate}.npz') as f:
                for k in alg:
                    l,edge=load(f,k)
                    now=measure(l,m.dx)
                    for kind in (['truth','stability'] if i<0 else ['stability']):
                        h=dict(case=path.name,key=m.key,z=z,domain='synthetic' if i<0 else 'native',reference=kind,method=k,rate=rate,mode=mode,input_db=float(f['input_db']),db=float(f['db']))
                        if kind=='truth':a,orig,re=gt,ref,core.surface(gt>0)
                        else:a,orig,re=clean[k][0],base[k],clean[k][1]
                        row,detail,pairs=compare_one(a,l,orig,now,edge,re,m,h,shapes)
                        if kind=='truth':
                            row.update(partial_included=(l[partial]>0).mean(),exterior_included=(l[ext]>0).mean())
                            for ii,shape in enumerate(shapes,1):hits.append(dict(**h,shape=shape,id=ii,hit=ii in dict(pairs)))
                        rows.append(row);details.extend(detail)
    pd.DataFrame(details).to_csv(path/'matches.csv',index=False)
    if hits:pd.DataFrame(hits).to_csv(path/'shapes.csv',index=False)
    pd.DataFrame(rows).to_csv(path/'scores.csv',index=False)
    print(path.name,flush=True)
if __name__=='__main__':
    a=np.zeros((10,10),int);a[2:6,2:6]=1
    assert assign(*overlap(a,a)[:3],.5)==[(1,1)]
    assert not assign(*overlap(a,a*0)[:3],.3)
    with ProcessPoolExecutor(4) as pool:list(pool.map(score,jobs2))
