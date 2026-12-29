"""Read back the archives, check object IDs, mask area, loop closure and volume links."""
from final_full import *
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
def verify():
    freeze_rules()
    known=pd.read_csv(old/'planes.csv').set_index(['key','z'])
    rows=[]
    for job in schedule():
        key=job['key'];z=job['z'];p=loc(key,z)
        for t in range(1200):
            if (p/'done.json').exists():break
            time.sleep(2)
        r=verify_one((key,z))
        assert known.loc[(key,z),'raw_sha']==r['raw_sha']
        d=pd.read_csv(p/'objects.csv')
        if len(d):
            assert d.uid.is_unique
            assert np.isclose(d.area.sum(),r['area_um2'])
            fit=d.a.notna()&d.b.notna()
            assert fit.sum()==r['ellipse_fits']
            unresolved=(d.radius_um<params[key]['width_um']/2)|~fit
            r['wall_scale_warning']=int(unresolved.sum())
            r['flag_area_pct']=100*d.area[unresolved].sum()/d.area.sum()
            r['single_pixel']=int((d.px==1).sum())
            # QC overlay only, no reclassification or refitting of frozen predictions
            np.savez_compressed(p/'qc.npz',uncertain_ids=d.id[unresolved].to_numpy(dtype='int32'),missing_fit=d.id[~fit].to_numpy(dtype='int32'))
        else:r.update(wall_scale_warning=0,flag_area_pct=np.nan,single_pixel=0)
        r['warning']=f"{r['wall_scale_warning']} wall-scale or fit warnings / provisional"
        rows.append(r)
        if len(rows)%50==0:print(len(rows),'verified',flush=True)
    stats=pd.DataFrame(rows)
    assert len(stats)==725 and not stats.duplicated(['key','z']).any()
    stats.to_csv(F/'planes.csv',index=False)
    g=stats.groupby('key')
    table=g[['objects','ellipse_fits','single_pixel','wall_scale_warning','unresolved']].sum().join(g[['density_mm2','occupancy_pct']].mean())
    table['planes']=g.size();table['empty']=g.objects.apply(lambda x:(x==0).sum())
    table.to_csv(F/'configurations.csv');print(table.to_string())
    import gzip
    with gzip.open(F/'morphometry.csv.gz','wt',compresslevel=2) as out:
        header=None
        for r in stats.itertuples():
            if not r.objects:continue
            with (root/r.path/'objects.csv').open() as fp:
                h=next(fp)
                if header is None:out.write(h);header=h
                assert h==header
                shutil.copyfileobj(fp,out)
    (F/'verified.json').write_text(json.dumps(dict(processed=725,provisional=725,accepted=0,sections=int(stats.objects.sum()),fits=int(stats.ellipse_fits.sum()))))
if __name__=='__main__':verify()
