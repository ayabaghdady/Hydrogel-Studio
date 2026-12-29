"""Verify the frozen development gate. Output always means proposals, never ground truth."""
from auto_stress import *
def verify():
    jobs=list(schedule())
    assert len(jobs)==len(set((r['source'],r['C'],r['z']) for r in jobs))==725
    checks=pd.read_csv(D/'checks.csv')
    assert set(checks.name)=={t['name'] for t in meta}
    expected={'clean','contrast','ramp','rotate','scale','factor0.9','factor1.1','impulse1'}
    fail=[]
    for t in meta:
        data=checks[checks.name==t['name']]
        k=winner(t)
        assert len(data)==8 and set(data.condition)==expected and set(data.method)=={k}
        for r in data.to_dict('records'):
            if not (locked(t)[k]['eligible'] and acceptable(r,r) and r['passed']==True):fail.append([r['name'],k,r['condition']])
        with np.load(D/(t['name']+'_'+k+'.npz')) as file:
            assert file['labels'].shape==(1024,1024)
            assert np.array_equal(file['labels']>0,~(file['barrier']|file['open_network']))
    assert len(pd.read_csv(D/'sweep.csv'))==180
    assert len(pd.read_csv(D/'ellipse_diagnostics.csv'))==checks.query("condition=='clean'").n.sum()
    for f,h in zip(files,pd.read_csv(O/'training.csv').sha256[::2]):
        assert sha(root/'data/annotations'/f)==h
    return dict(jobs=len(jobs),failed=fail,disk_ok=shutil.disk_usage(D).free>gates['disk_GiB']*2**30)
def execute():
    if not __debug__:raise RuntimeError('Assertions required')
    result=verify()
    (D/'gate_status.json').write_text(json.dumps(result,indent=2))
    if result['failed'] or not result['disk_ok']:
        print('LOCKED',len(result['failed']),'failed cases. No production inference.');return
    dest=D/'proposals725';dest.mkdir(exist_ok=True)
    for job in schedule():
        key=job['key'];z=job['z'];m=cat[key]
        t=next(t for t in fields if t['key']==key)
        k=winner(t);pars=locked(t)[k]
        path=dest/f'{key}_{z:04d}.npz'
        if path.exists():
            with np.load(path) as old:
                assert old['labels'].shape==(m.Y,m.X) and old['method']==k
            continue
        st=np.stack([v.read_one(m,max(0,min(m.Z-1,h))) for h in range(z-1,z+2)]) if m.Z>1 else np.array([v.read_one(m,0)])
        data=segment(prepare(st,m,[k]),k,pars['f'],m,neck=pars['neck'])
        tmp=path.with_suffix('.tmp')
        with tmp.open('wb') as f:np.savez_compressed(f,method=k,labels=data['labels'],resolved=data['body'],open_network=data['opened'],barrier=data['wall'])
        tmp.replace(path)
if __name__=='__main__':execute()
