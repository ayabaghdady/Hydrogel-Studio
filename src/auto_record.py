"""Final readback, file receipts and report of post-selection diagnostics."""
from auto_release import verify
from auto_views import measure
from auto_summary import run as aggregate_stress
from auto_methods import *
import nbformat,sys,platform
def finish():
    aggregate_stress()
    status=verify()
    assert len(status['failed'])==17 and not (D/'proposals725').exists()
    for path in (root/'notebooks').glob('1[12]_*.ipynb'):
        n=nbformat.read(path,4)
        assert all(c.execution_count and not any(o.output_type=='error' for o in c.outputs) for c in n.cells if c.cell_type=='code')
    signal=pd.read_csv(D/'signal_stress.csv')
    assert len(signal)==48
    summary=[];objects=[]
    for t in meta[4:]:
        name=t['name'];m=cat[t['key']]
        ids=np.load(D/(name+'_signal_instances.npz'))['labels']
        det,loops=measure(ids,m.dx)
        np.savez_compressed(D/(name+'_signal_contours.npz'),**loops)
        for obj in det:objects.append(dict(name=name,**obj))
        sizes=np.sort(np.bincount(ids.ravel())[1:])[::-1]
        assert len(det)==signal.query("name==@name and condition=='clean'").n.iloc[0]
        summary.append(dict(name=name,z=t['z'],n=len(det),largest_two_fraction=sizes[:2].sum()/sizes.sum(),objects_for_95pct_area=1+int(np.searchsorted(sizes.cumsum(),.95*sizes.sum())),whole_frame_count_per_mm2=len(det)/(m.X*m.Y*m.dx*m.dy/1e6)))
    pd.DataFrame(objects).to_csv(D/'signal_ellipses.csv',index=False)
    print(pd.DataFrame(summary).to_string(index=False))
    pd.DataFrame(summary).to_csv(D/'signal_concentration.csv',index=False)
    logs={}
    for path in sorted(D.glob('*.npz')):
        with np.load(path,allow_pickle=False) as pack:
            for k in pack.files:
                a=pack[k]
                assert np.isfinite(a).all(),path
        logs[path.name]='verified'
    (D/'execution_log.json').write_text(json.dumps(dict(python=sys.version,platform=platform.platform(),numpy=np.__version__,pandas=pd.__version__,gate=status,stages={p.name:len(pd.read_csv(p)) for p in D.glob('*.csv')},checked=logs),indent=2))
    files_=list(D.iterdir())+list((root/'notebooks').glob('1[12]_*.ipynb'))
    pd.DataFrame([dict(path=x.relative_to(root).as_posix(),bytes=x.stat().st_size,sha256=sha(x)) for x in files_ if x.is_file() and x.name!='inventory.csv']).to_csv(D/'inventory.csv',index=False)
if __name__=='__main__':finish()
