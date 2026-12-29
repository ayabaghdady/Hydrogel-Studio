from studio.def_cover import *
from studio.sel_arms import af,nt
from auto_methods import manual
def audit():
    cov=pd.read_csv(OUT/'final_verify/coverage.csv')
    assert len(cov)==725 and not cov.duplicated(['key','z']).any()
    delta=[]
    for p,v in json.loads((D/'manifest.json').read_text()).items():
        if hashlib.sha256((ROOT/p).read_bytes()).hexdigest()!=v:delta.append(p)
    print(delta,flush=True)
    for r in cov.itertuples():
        assert hashlib.sha256((D/r.key/f'section{r.z}.npz').read_bytes()).hexdigest()==r.sha256
    (F/'archived.json').write_text(json.dumps(dict(verified=len(cov),count=int(cov.n.sum()),differences=delta)))
    rows=[]
    for k in list(cat)[:2]:
        reg=json.loads(next((ROOT/'data/annotations').glob(f'{k}_0_review_*.json')).read_text(encoding='utf-8-sig'))
        x,y=reg['x'],reg['y'];i,w=manual(k)
        f=np.load(B/f'{k}_dev.npz')
        for method in ['Modular','Competition','Augment','Contrast']:
            a=f[method] if method!='Contrast' else np.load(S/f'contrast/native_{k}_-1/auto_0_0.npz')[method]
            a=a[y:y+i.shape[0],x:x+i.shape[1]]>0
            rows.append(dict(key=k,method=method,interior=a[i].mean(),wall=a[w].mean()))
    pd.DataFrame(rows).to_csv(F/'sparse.csv',index=False)
    rows=[]
    for k,z in [('C2_AF555',52),('C3_AF555',140),('C3_AF555',217),('C3_AF555',299)]:
        m=cat[k];st=stack(m,z)
        for rate in [0,1,5,10]:
            arms=af(filtered(nt(st,m,z,rate),m,'auto'),m)
            if not rate:refs=arms
            for name,l in arms.items():
                rows.append(dict(key=k,z=z,rate=rate,method=name,**metric(refs[name],l,m.dx)))
        pd.DataFrame(rows).to_csv(F/'mechanisms.csv',index=False)
        print(k,z,flush=True)
if __name__=='__main__':audit()
