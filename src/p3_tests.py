from p3_model import *
from phys_protocol import masks as original_masks
from phys_measure import summary as simple
def summary(l,dx):
    out,t=simple(l,dx)
    out['mean_eccentricity']=np.sqrt((1-(t.b/t.a)**2).clip(0,1)).mean() if len(t) else np.nan
    out['mean_radial_rms']=t.radial_rms.mean() if len(t) else np.nan
    return out,t
def masks(a,b,dx,tol):
    d,p=original_masks(a,b,dx,tol)
    if not d['ref_n']:
        d.update(dn=np.nan,da=np.nan)
        if not d['n']:
            for k in ['iou','dice','bp','br','bf','instance_f1']:d[k]=np.nan
    return d,p
def process(job):
    key,z,role=job;m=cat[key];tag=f'{key}_{z}_{role}'
    dest=R/(tag+'_stress.csv')
    if dest.exists():return
    if role.startswith('crop'):
        t=next(t for t in meta if t['name']==key+'_'+role[-1])
        st=get(t)
    else:st=stack(m,z)
    a=signal(st,m);l=a['labels']*a['body'];rows=[]
    if role.startswith('crop'):ok=bool(support(t,a)['manual_ok'])
    else:ok=True
    for kind,other,f,s in stress(st,m):
        b=signal(other,m,s,f);ref,pred=align(l,b['labels']*b['body'],kind)
        d,_=masks(ref,pred,m.dx,params[key]['sigma'])
        rows.append(dict(tag=tag,role=role,kind=kind,key=key,z=z,area=a['area'],**d,passed=bool(eligible(a) and eligible(b) and ok and acceptable(a,d))))
    np.savez_compressed(R/(tag+'.npz'),labels=a['labels'],persistent=l,open_network=a['opened'],wall=a['wall'])
    a['ev'].to_csv(R/(tag+'_evidence.csv'),index=False)
    obs,curves=morphology(l,m.dx)
    obs.to_csv(R/(tag+'_objects.csv'),index=False)
    np.savez_compressed(R/(tag+'_contours.npz'),**curves)
    pd.DataFrame(rows).to_csv(dest,index=False)
    print(tag,a['n'],[r['kind'] for r in rows if not r['passed']],flush=True)
jobs=[(k,z,role) for role in ['dev','assessment'] for k,zs in plan[role].items() for z in zs]+[(t['key'],t['z'],'crop'+t['name'][-1]) for t in meta]
def ps(a,b,m):
    assert a.shape==b.shape and min(a.min(),b.min())>=0 and max(a.max(),b.max())<=m.peak
    mse=np.mean((a.astype(float)-b)**2)
    return 10*np.log10(m.peak**2/mse) if mse else np.inf
def detect(st,m,full):
    if full:
        d=signal(st,m)
        yield 'Corrected',d['labels']*d['body'],core.surface(d['body'])
    else:
        yield from classical(st,m)
def calc(t,full):
    m=cat[t['key']];tag=m.key+('_full' if full else '_local')
    path=R/(tag+'_noise.csv')
    if path.exists():return
    st=stack(m,t['z']) if full else get(t)
    if not full:
        x,y=(0,0) if m.Z==1 else (384,256)
        st=st[:,y:y+512,x:x+512].copy()
    mid=len(st)//2
    rows=[];paired=[]
    ref={k:(l,b,*summary(l,m.dx)) for k,l,b in detect(st,m,full)}
    for rate in plan['rates']:
        noisy=corrupt(st,m,rate)
        for group,a in [('unfiltered',noisy),('median3',median(noisy))]:
            for k,l,b in detect(a,m,full):
                clean,edge,orig,ot=ref[k]
                now,nt=summary(l,m.dx)
                d,pairs=masks(clean,l,m.dx,params[m.key]['sigma'])
                bp,br,bf=boundary(edge,b,m.dx,params[m.key]['sigma'])
                head=dict(key=m.key,z=t['z'],method=k,rate=rate,branch=group,psnr_input=ps(st[mid],noisy[mid],m),psnr_processed=ps(st[mid],a[mid],m))
                row=dict(**head,**d,detector_boundary_f1=bf if clean.any() or l.any() else np.nan)
                for q,v0 in orig.items():
                    row['clean_'+q]=v0;row[q]=now[q]
                    row['err_'+q]=abs(now[q]-v0)/abs(v0) if v0 and np.isfinite(v0) else np.nan
                if pairs:
                    L=ot.set_index('id');P=nt.set_index('id')
                    for i,j in pairs:
                        r=L.loc[i];p=P.loc[j]
                        item=dict(**head,clean_id=i,new_id=j,center_shift_um=np.hypot(r.x_um-p.x_um,r.y_um-p.y_um),angle_change_deg=abs((r.angle_deg-p.angle_deg+90)%180-90))
                        for q in ['area','ellipse','a','b','aspect','perimeter','circularity']:
                            item['err_'+q]=abs(p[q]-r[q])/r[q] if r[q]>0 else np.nan
                        paired.append(item)
                rows.append(row)
    pd.DataFrame(paired).to_csv(R/(tag+'_pairs.csv'),index=False)
    pd.DataFrame(rows).to_csv(path,index=False);print(tag,len(rows),flush=True)
def aggregate():
    data=pd.concat([pd.read_csv(x) for x in R.glob('*_noise.csv')],ignore_index=True)
    assert len(data)==60
    data.to_csv(R/'impulses.csv',index=False)
    rows=[]
    for keys,g in data.groupby(['key','method','branch']):
        g=g.sort_values('rate')
        for metric in [k for k in g.columns if k.startswith('err_')]:
            obs=g[metric].to_numpy();bad=np.flatnonzero(obs>.1)
            i=int(bad[0]) if len(bad) else None
            state='no observed crossing' if np.isfinite(obs).all() else 'incomplete'
            if not np.isfinite(obs).any():state='undefined'
            if i is not None:state='above at first rate' if i==0 else 'bracket' if np.isfinite(obs[i-1]) else 'prior undefined'
            rows.append(dict(zip(['key','method','branch'],keys),metric=metric[4:],state=state,
                 first_bad_rate=g.iloc[i].rate if i is not None else None,
                 last_good_input_db=g.iloc[i-1].psnr_input if state=='bracket' else None,
                 first_bad_input_db=g.iloc[i].psnr_input if i is not None else None,
                 first_bad_processed_db=g.iloc[i].psnr_processed if i is not None else None,
                 recoveries=int((obs[i+1:]<=.1).sum()) if i is not None else 0))
    pd.DataFrame(rows).to_csv(R/'critical.csv',index=False)
if __name__=='__main__':
    freeze()
    with ThreadPoolExecutor(2) as pool:list(pool.map(lambda p:calc(*p),[(t,f) for f in [True] for t in fields]))
    aggregate()
    with ThreadPoolExecutor(2) as pool:list(pool.map(process,jobs))
