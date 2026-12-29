"""Read back the archives, check object IDs, mask area, loop closure and volume links."""
from p3_full import *
def schedule():return [dict(key=m.key,z=z) for m in cat.values() for z in range(m.Z)]
import csv
def verify_one(item):
    key,z=item;m=cat[key];folder=loc(key,z)
    rec=json.loads((folder/'done.json').read_text())
    assert rec['key']==key and rec['z']==z and rec['channel']==m.C
    for name,length in rec.pop('sizes').items():assert (folder/name).stat().st_size==length>0
    with Image.open(folder/'overlay.jpg') as im:assert im.size==(m.X,m.Y);im.load()
    state=np.array(Image.open(folder/'mask.png'))
    assert state.shape==(m.Y,m.X) and state.max()<=3
    with np.load(folder/'geometry.npz',allow_pickle=False) as data:
        l=data['labels'];p=data['points'];n=data['lengths'].astype(int)
        assert np.array_equal(l>0,(state==1)|(state==2)) and n.sum()==len(p)
        if len(p):
            assert np.array_equal(p[np.cumsum(n)-n],p[np.cumsum(n)-1])
            assert np.isfinite(p).all()
        counts=np.bincount(l[state==1])
        ids=np.flatnonzero(counts)
        assert np.array_equal(ids,np.unique(p[:,0]))
    with (folder/'objects.csv').open() as f:obj=list(csv.DictReader(f))
    assert len(obj)==len(ids)==rec['objects']
    assert all(int(x['px'])==counts[int(x['id'])] and int(x['id'])==i for i,x in zip(ids,obj))
    assert np.isclose(rec['area_um2'],counts.sum()*m.dx*m.dy)
    assert np.isclose(rec['occupancy_pct'],100*counts.sum()/state.size)
    rec['archive_sha']=sha(folder/'geometry.npz')
    rec['path']=folder.relative_to(root).as_posix()
    return rec
def verified(k):
    return B/k/'verified.csv'
def aggregate(wait=False):
    freeze();start=time.time()
    for key,m in cat.items():
        dest=verified(key)
        if dest.exists():continue
        jobs_=[(key,z) for z in range(m.Z)]
        while not all((loc(*j)/'done.json').exists() for j in jobs_):
            if not wait or time.time()-start>2000:raise ValueError('Missing '+key)
            time.sleep(8)
        with ThreadPoolExecutor(2) as pool:records=list(pool.map(verify_one,jobs_))
        pd.DataFrame(records).to_csv(dest,index=False)
        print(key,len(records),'verified',flush=True)
    stats=pd.concat([pd.read_csv(verified(k)) for k in cat],ignore_index=True)
    assert len(stats)==725 and not stats.duplicated(['key','z']).any()
    assert set(zip(stats.key,stats.z))==set((j['key'],j['z']) for j in schedule())
    stats.to_csv(R/'planes.csv',index=False)
    obs=pd.concat([pd.read_csv(root/r.path/'objects.csv') for r in stats.itertuples() if r.objects],ignore_index=True)
    assert len(obs)==stats.objects.sum() and obs.uid.is_unique
    obs.to_csv(R/'morphometry.csv',index=False)
    out=stats.groupby('key').agg(planes=('z','size'),candidate_sections=('objects','sum'),ellipse_fits=('ellipse_fits','sum'),zero_planes=('objects',lambda n:(n==0).sum()),unresolved=('unresolved','sum'),mean_density_mm2=('density_mm2','mean'),mean_occupancy_pct=('occupancy_pct','mean'),median_occupancy_pct=('occupancy_pct','median'),mean_open_fraction=('open_fraction','mean'))
    out.to_csv(R/'configurations.csv')
    print(out.to_string())
    tests=pd.concat([pd.read_csv(x) for x in R.glob('*_stress.csv')],ignore_index=True)
    assert len(tests)==192
    tests.to_csv(R/'invariance.csv',index=False)
    failed=tests[~tests.passed].groupby('key').size().to_dict()
    stats['failed_in_channel']=stats.key.map(failed).fillna(0).astype(int)
    stats['warning']=np.where(stats.objects.eq(0),'no persistent sections',np.where(stats.failed_in_channel.gt(0),'development checks failed','no independent ground truth'))
    stats.to_csv(R/'coverage_flags.csv',index=False)
    (R/'release.json').write_text(json.dumps(dict(processed=len(stats),failed_io=0,accepted=0,provisional=len(stats),failed_gate_checks=failed,gate='LOCKED' if failed else 'REVIEW'),indent=2))
if __name__=='__main__':aggregate('wait' in sys.argv)
