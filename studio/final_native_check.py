from studio.final_challenge import *
from mod_native import metric
def check_one(k,z):
    m=cat[k];st=stack(m,z);rows=[]
    prior=pd.read_csv(OUT/f'targeted_review/full{k}_{z}.csv')
    for seed in [0,202000,202001]:
        if not seed and k.startswith('C1'):
            f=np.load(V/f'challenge_{k}.npz');pair=(f['observed'],f['trial'])
        else:pair=challenge(filtered(noisy(st,m,10,seed) if seed else st,m,'auto'),m)
        if not seed:refs=pair
        for name,a,l in zip(['Modular','Challenge'],refs,pair):
            h=metric(a,l,m.dx)
            if name=='Modular':
                u=prior[(prior.method==name)&(prior.seed==seed)].iloc[0]
                assert np.allclose([h[x] for x in ('ref','count','iou','f1')],[u[x] for x in ('ref','count','iou','f1')])
            rows.append(dict(key=k,z=z,seed=seed,method=name,**h))
    print(k,z,flush=True)
    return rows
if __name__=='__main__':
    from concurrent.futures import ProcessPoolExecutor
    assert hashlib.sha256(Path('studio/final_challenge.py').read_bytes()).hexdigest()==json.loads((V/'challenge_lock.json').read_text())['code']
    with ProcessPoolExecutor(2) as pool:
        a=pd.DataFrame(sum(pool.map(check_one,['C3_AF555','C1_DsRed','C3_AF555','C1_Bright'],[245,0,359,0]),[]))
    a.to_csv(V/'native.csv',index=False)
    print(a[a.seed>0].groupby(['key','z','method'])[['ref','count','f1','iou','err_count']].mean())
