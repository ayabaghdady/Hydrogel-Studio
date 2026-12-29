from auto_methods import *
def locked(t):return json.loads((D/(t['key']+'_0_lock.json')).read_text())
def winner(t):
    ks=locked(t)
    return max(ks,key=lambda k:(ks[k]['eligible'],ks[k]['manual_ok'],ks[k]['worst_iou'],-ks[k]['worst_dn']))
def variants(st,m,all_rates):
    rng=np.random.default_rng(seed)
    mid=len(st)//2
    for rate in ([1,5,10,20,30,50] if all_rates else [1]):
        a=st.copy()
        for plane in a:
            idx=rng.choice(plane.size,round(rate/100*plane.size),replace=False)
            plane.flat[idx]=rng.integers(2,size=len(idx))*m.peak
        b=np.stack([cv2.medianBlur(x,3) for x in a])
        ps=lambda x:float(10*np.log10(m.peak**2/np.maximum(np.mean((st[mid].astype(float)-x[mid])**2),1e-12)))
        yield 'impulse'+str(rate),b,1.,ps(a),ps(b)
    clip=lambda x:np.clip(x,0,m.peak).astype('uint16')
    yield 'contrast',clip(.8*st+.2*np.median(st)),1.,None,None
    yield 'ramp',clip(st*np.linspace(.85,1.15,st.shape[-1])),1.,None,None
    yield 'rotate',np.rot90(st,axes=(1,2)).copy(),1.,None,None
    yield 'scale',np.stack([cv2.resize(x,None,fx=.8,fy=.8,interpolation=cv2.INTER_AREA) for x in st]),.8,None,None
def process(t,small=False):
    m=cat[t['key']];name=t['name'];lock=locked(t);w=winner(t)
    dest=D/(name+('_probe.csv' if small else '_gate.csv'))
    if dest.exists():return
    st=get(t);rows=[]
    if small:st=st[:,384:640,384:640].copy()
    pre=prepare(st,m,methods,None if small else dict(np.load(D/(name+'_scores.npz'))))
    base={}
    def evaluate(k,condition,q,scale=1.,f=1.,before=None,after=None):
        d=lock[k]
        a=segment(q,k,f*d['f'],m,scale,d['neck'])
        if condition=='rotate':a['body']=np.rot90(a['body'],-1)
        if condition=='clean':
            base[k]=a
            if not small and t not in fields:save(name,k,a)
        delta=compare(base[k],a)
        rows.append(dict(name=name,method=k,chosen=k==w,condition=condition,psnr_noisy=before,psnr_median=after,**stats(a),**delta,passed=acceptable(base[k],delta) and d['eligible']))
    for k in methods:
        evaluate(k,'clean',pre)
        if not small:
            for mult in [.9,1.1]:evaluate(k,'factor'+str(mult),pre,f=mult)
    for cond,a,s,before,after in variants(st,m,small):
        keys=methods if small else [w]
        q=prepare(a,m,keys,scale=s)
        for k in keys:evaluate(k,cond,q,s,before=before,after=after)
    pd.DataFrame(rows).to_csv(dest,index=False)
    print(name,small,w,[r['condition'] for r in rows if r['chosen'] and not r['passed']],flush=True)
def main(small):
    with ThreadPoolExecutor(2) as pool:list(pool.map(lambda t:process(t,small),fields if small else meta))
if __name__=='__main__':
    import sys
    main('probe' in sys.argv)

