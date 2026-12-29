"""Paired AF diagnostic. Retain all original labels as observations."""
from studio.bt_probe import *
from mod_trace import nt
def support(st,m,scale=1,prepared=False):
    a=st if prepared else (filtered(st,m,'auto') if scale==1 else np.stack([guard(x,m,scale) for x in st]))
    d=run0(a,m,scale,mode='raw')
    dx,s,r=sampling(m,scale)
    _,_,v,route,t=region(a,m,scale,mode='raw')
    l=d['measured'];out=l.copy()
    # Test continued enclosure after an extra acquisition-scale smoothing.
    u=blur(v,s)
    cc,_,_=label(u<=t)
    x,y,vv,frac=overlap(l,cc)
    good=np.zeros(int(l.max())+1,bool)
    if len(x):
        n=np.bincount(l.ravel());b=np.bincount(cc.ravel())
        common=vv*(n[x]+b[y])/(1+vv)
        good[x[common>n[x]/2]]=True
    out[~good[l]]=0
    # Merge a weak seam only if it crosses a wide neck and has no supporting intensity ridge.
    dist=core_distance(d['region']>0,dx)
    heights=maxima(l,dist,int(l.max())+1)
    g=cv2.magnitude(cv2.Sobel(v,-1,1,0),cv2.Sobel(v,-1,0,1))
    cut=core.threshold_otsu(g[::4,::4])
    seams={}
    for ids,p,q in [(out,dist,g),(out.T,dist.T,g.T)]:
        hit=(ids[1:]>0)&(ids[:-1]>0)&(ids[1:]!=ids[:-1])
        for i,j,z,h in zip(ids[1:][hit],ids[:-1][hit],np.minimum(p[1:][hit],p[:-1][hit]),np.maximum(q[1:][hit],q[:-1][hit])):
            seams.setdefault((min(i,j),max(i,j)),[]).append((z,h))
    lut=np.arange(int(l.max())+1,dtype='i')
    for (i,j),vals in seams.items():
        z,h=np.array(vals).T
        if np.max(z)>=min(heights[i],heights[j])/2 and np.median(h)<cut:lut[lut==lut[j]]=lut[i]
    out=eligible(lut[out],dx,r)[0]
    return out,d
def job(pair):
    k,z=pair;m=cat[k];st=stack(m,z)
    scores=[];trans=[]
    for rate in [0,1,5,10]:
        l,d=support(nt(st,m,z,rate),m)
        if not rate:
            ref=l;parents=d['parents']
            baseline=d['measured']
            assert np.array_equal(baseline,np.load(M/f'{k}_{z}'/'labels0.npz')['measured'])
            png(B/f'{k}_{z}_test.png',np.hstack([overlay(st[1],b) for b in [baseline,l]]))
            np.savez_compressed(B/f'{k}_{z}_test.npz',labels=l,baseline=baseline,markers=d['markers'])
        scores.append(dict(key=k,z=z,kind='noise'+str(rate),**metric(ref,l,m.dx)))
    crop=st[:,768:1280,768:1280].copy()
    old=support(crop,m)[0]
    for kind,a,_,scale in stress(crop,m):
        if kind in ('low','high','median1'):continue
        x,y=align(old,support(a,m,scale)[0],kind)
        trans.append(dict(key=k,z=z,kind=kind,**metric(x,y,m.dx)))
    pd.DataFrame(scores+trans).to_csv(B/f'checks_{k}_{z}.csv',index=False)
    def ok(t):return t['ref']>0 and t['iou']>=G['iou'] and t['err_count']<=G['count'] and t['err_occupancy']<=G['area']
    # Preserve the nonempty set of original transformation references.
    prior=pd.read_csv(M/f'{k}_{z}'/'transforms.csv')
    required=set(prior[prior.ref>0].kind)
    failed=[t['kind'] for t in scores[1:]+trans if (t['ref']>0 or t['kind'] in required) and not ok(t)]
    oldd=repaired(st,m,debug=True);ev=oldd['ev'];cc=oldd['trace'][2]
    dx,s,r=sampling(m)
    valid=maxima(cc,core_distance(cc>0,dx),int(cc.max())+1)>=r
    retained=np.isin(cc,ev.parent[ev.persistence>.5])&valid[cc]
    retention=(ref[retained]>0).mean()
    assert retained.sum()==oldd['rec']['supported_pixels']
    if retention<1-G['area'] or not np.isfinite(retention):failed.append('retention')
    if z==217 and np.mean(ref[cc==np.bincount(cc.ravel())[1:].argmax()+1]>0)<1-G['area']:failed.append('largest')
    if scores[0]['count']>parents*(1+G['count']):failed.append('fragmentation')
    if not ref.any() or (ref>0).mean()>G['max_occupancy']:failed.append('occupancy')
    result=dict(key=k,z=z,parents=parents,before=len(np.unique(baseline))-1,after=scores[0]['count'],retained=retention,passed=not failed,failed=' '.join(failed))
    print(result,flush=True)
    return result
if __name__=='__main__':
    with ProcessPoolExecutor(2) as pool:
        out=list(pool.map(job,[(u.key,u.z) for u in gates[~gates.passed].itertuples()]))
    pd.DataFrame(out).to_csv(B/'gate_result.csv',index=False)
