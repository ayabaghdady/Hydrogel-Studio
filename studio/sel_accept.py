from studio.sel_arms import *
from studio.sel_domain import classify
def predict(st,m):
    methods=deterministic(st,m)
    methods.update(planar(st,m) if m.Z==1 else af(st,m))
    methods['Modular']=run0(st,m,mode='raw')['measured']
    return methods
def accept(job):
    measure_run('accept',job,predict)
    j,h=job;k=list(cat)[j];m=cat[k]
    p=S/f'accept/unseen_{k}_{h}'
    st=np.load(p/'case.npz')['stack']
    raw=np.load(p/'auto_0_0.npz')['Modular']
    shifted=next(t[1] for t in stress(st,m) if t[0]=='translate')
    valid=np.zeros(st.shape[1:],bool);valid[9:,13:]=True
    assert np.array_equal(shifted[:,9:,13:],st[:,:-9,:-13])
    l=run0(shifted,m)['measured'];new,status=classify(l,valid)
    rows=[]
    for tag,a in [('Modular',l),('Domain',new)]:
        x,y=align(raw,a,'translate')
        rows.append(dict(key=k,scene=h,method=tag,**metric(x,y,m.dx)))
    pd.DataFrame(rows).to_csv(p/'translation.csv',index=False)
if __name__=='__main__':
    files=list(Path('studio').glob('sel_*.py'))+[Path('src/mod_model.py'),Path('src/phys_protocol.py'),Path('src/repair_model.py'),Path('studio/bt_planar.py')]
    f=S/'acceptance_lock.json'
    c=dict(h=[9,10,11],cut=.5,seed=102671432,files={str(x):hashlib.sha256(x.read_bytes()).hexdigest() for x in files})
    if not f.exists():f.write_text(json.dumps(c,indent=2))
    assert json.loads(f.read_text())==c
    with ProcessPoolExecutor(2) as pool:list(pool.map(accept,[(j,h) for h in c['h'] for j in range(5)]))
