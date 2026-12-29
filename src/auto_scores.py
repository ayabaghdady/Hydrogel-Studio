from auto_seeds import *
from concurrent.futures import ThreadPoolExecutor
def balance():
    xs,ys=baseline()
    for t in fields[2:]:
        name=t['name'];m=cat[t['key']]
        with np.load(D/(name+'_pseudo1.npz')) as file:
            ids=file['sampled'];c=file['pseudo_only'].ravel()[ids]
        rng=np.random.default_rng(seed)
        count=min((c==1).sum(),(c==2).sum())
        a=get(t)[1];X=predictors(a,params[m.key],1,m.peak).reshape(-1,len(names))
        for k in (1,2):
            xs.append(X[rng.choice(ids[c==k],count,replace=False)]);ys.extend([k]*count)
    np.save(D/'balanced.npy',fit(np.concatenate(xs),ys,seed))
paths={'RF':O/'forest.npy','Semi1':D/'model1.npy','Semi2':D/'model2.npy','Balanced':D/'balanced.npy'}
def scores(a,m):
    X=predictors(a,params[m.key],-1 if m.key=='C1_Bright' else 1,m.peak)
    return {k:votes(np.load(path),X) for k,path in paths.items()}
def cache(t):
    path=D/(t['name']+'_scores.npz')
    if path.exists():return
    st=get(t);a=st[len(st)//2];m=cat[t['key']]
    data=scores(a,m)
    if t['name'].endswith('_0'):np.testing.assert_allclose(data['RF'],np.load(O/(t['name']+'.npz'))['raw'],atol=1e-6)
    with path.with_suffix('.tmp').open('wb') as f:np.savez_compressed(f,**data)
    path.with_suffix('.tmp').replace(path)
    print(t['name'],flush=True)
if __name__=='__main__':
    if not (D/'balanced.npy').exists():balance()
    with ThreadPoolExecutor(2) as pool:list(pool.map(cache,fields+[t for t in meta if t not in fields]))

