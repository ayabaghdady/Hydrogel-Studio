from auto_scores import *
from hyb_classical import cfg as options
from sparse_review_policy import sparse
from functools import lru_cache
methods=core.methods+list(paths)+['Local','Hybrid']
gates=policy['gate']
def prepare(st,m,needed,cache=None,scale=1.):
    p=dict(params[m.key]);p['dx']=m.dx/scale
    a=st[len(st)//2];sign=-1 if m.key=='C1_Bright' else 1
    s=p['sigma']/p['dx'];out={}
    if any(k in needed for k in ['Sobel','Canny','Otsu','Watershed','Hybrid']):
        rel=smooth(a,p)*sign
        out.update(rel=rel,cut=core.threshold_otsu(rel))
        if 'Sobel' in needed or 'Canny' in needed:
            g,keep=core.gradient(rel,(p['dx'],)*2)
            out.update(g=g,keep=keep,high=core.threshold_otsu(g))
    if 'Local' in needed or 'Hybrid' in needed:
        # Contrast over a broad background without normalizing away dim wall signal.
        w=np.ones(len(st))
        if len(st)>1:w[::2]=np.exp(-.5*(m.dz/p['width_um'])**2)
        u=nd.gaussian_filter(np.average(st,axis=0,weights=w).astype('f'),s)
        local=sign*(u-nd.uniform_filter(u,2*round(12*s)+1))
        out.update(local=local,threshold=core.threshold_otsu(local))
    for k in set(needed)&(set(paths)|{'Hybrid'}):
        name='Balanced' if k=='Hybrid' else k
        if cache is None:
            if 'X' not in out:out['X']=predictors(a,p,sign,m.peak)
            q=votes(np.load(paths[name]),out['X'])
        else:q=cache[name]
        if k=='Hybrid':
            # Score pooling plus an empirical wall-contrast veto. No bridge or hole filling.
            q=nd.gaussian_filter(q,3*s)
        out[k]=q
    return out
def segment(pre,k,f,m,scale=1.,neck=1.):
    p=params[m.key];dx=m.dx/scale
    if k in ('Sobel','Canny'):
        keep=pre['keep'];g=pre['g'];hi=pre['high']*f
        wall=keep&(g>hi)
        if k=='Canny':wall=core.follow(keep&(g>hi*options['weak_ratio']),wall,np.ones((3,3),bool))
    elif k=='Otsu':wall=pre['rel']>pre['cut']+(f-1)*abs(pre['cut'])
    elif k=='Watershed':wall=pre['rel']>=(f-1)*pre['rel'].std()
    elif k=='Local':wall=pre['local']>pre['threshold']+(f-1)*abs(pre['threshold'])
    else:
        wall=pre[k]<=.5*f
        if k=='Hybrid':wall |= pre['local']>pre['threshold']
    cc,n=nd.label(~wall)
    openIDs=core.frame_ids(cc,[0,1])
    opened=np.isin(cc,openIDs)&~wall
    cc[opened]=0
    if k=='Watershed' and cc.any():
        cc,_=core.bodies(cc>0,core.distance(cc>0,(dx,dx)),(dx,dx),p['sigma'],True,neck,2)
    counts=np.bincount(cc.ravel());counts[0]=0
    keep=counts*dx**2>=np.pi*(p['width_um']/2)**2
    body=keep[cc]
    return dict(labels=cc,body=body,opened=opened,wall=wall,n=int(keep.sum()),area=float(body.mean()),all_ids=int((counts>0).sum()),single=int((counts==1).sum()),open_fraction=float(opened.mean()),wall_fraction=float(wall.mean()))
def stats(d):return {k:v for k,v in d.items() if not isinstance(v,np.ndarray)}
def compare(a,b):
    x,y=a['body'],b['body']
    if x.shape!=y.shape:y=cv2.resize(y.astype('uint8'),x.shape[::-1],interpolation=cv2.INTER_NEAREST)>0
    union=(x|y).sum()
    return dict(iou=float((x&y).sum()/union) if union else 0.,dn=abs(a['n']-b['n'])/max(1,a['n']),da=abs(a['area']-b['area'])/max(1e-12,a['area']))
@lru_cache(None)
def manual(key):
    c,b,use=sparse(root/'data/annotations'/files[int(key=='C1_DsRed')])
    return use&(c==1),use&(c==2)
def support(t,d):
    if not t['name'].startswith('C1') or t not in fields:return dict(interior=None,wall_hit=None,manual_ok=True)
    interior,wall=manual(t['key'])
    a=d['body'][interior].mean();b=d['body'][wall].mean()
    return dict(interior=a,wall_hit=b,manual_ok=bool(a>=gates['min_c1_interior_support'] and b<=gates['max_c1_wall_inclusion']))
def acceptable(a,delta):
    return bool(a['n']>=1 and a['area']<=gates['max_enclosed_fraction'] and delta['iou']>=gates['min_mask_iou'] and delta['dn']<=gates['max_count_change'] and delta['da']<=gates['max_area_change'])
def save(name,k,d):
    np.savez_compressed(D/f'{name}_{k}.npz',labels=d['labels'],resolved=d['body'],open_network=d['opened'],barrier=d['wall'])
def tune(t):
    m=cat[t['key']];name=t['name'];st=get(t)
    cache=D/(name+'_scores.npz')
    pre=prepare(st,m,methods,dict(np.load(cache)))
    rows=[];best={}
    for k in methods:
        options_=[]
        for f in [1.,.8,1.2]:
            for neck in ([1.,.5,2.] if k=='Watershed' else [1.]):
                a=segment(pre,k,f,m,neck=neck)
                differences=[compare(a,segment(pre,k,f*v,m,neck=neck)) for v in [.9,1.1]]
                row=dict(field=name,method=k,f=f,neck=neck,**stats(a),**support(t,a),worst_iou=min(d['iou'] for d in differences),worst_dn=max(d['dn'] for d in differences),worst_da=max(d['da'] for d in differences))
                row['eligible']=row['manual_ok'] and all(acceptable(a,d) for d in differences)
                rows.append(row);options_.append(row)
        pick=max(options_,key=lambda r:(r['eligible'],r['manual_ok'],r['worst_iou'],-r['worst_dn']))
        best[k]=pick
        save(name,k,segment(pre,k,pick['f'],m,neck=pick['neck']))
    pd.DataFrame(rows).to_csv(D/(name+'_sweep.csv'),index=False)
    (D/(name+'_lock.json')).write_text(json.dumps(best,indent=2))
    print(name,[k for k,r in best.items() if r['eligible']],flush=True)
if __name__=='__main__':
    for t in fields:
        if not (D/(t['name']+'_lock.json')).exists():tune(t)

