"""Read back outputs without changing detection. Crosswalk prior ambiguous IDs."""
from repair_fields import *
if __name__=='__main__':
    lock()
    r=pd.read_csv(B0/'fields.csv').query("context=='full'")
    q=r.pivot(index=['key','z'],columns='mode',values=['objects','single','occupancy'])
    q.columns=['_'.join(v) for v in q.columns]
    q.join(pd.read_csv(B0/'gates.csv').set_index(['key','z'])).to_csv(B0/'comparison.csv')
    for job in native_jobs:
        p=folder(*job)
        with Image.open(p/'comparison.jpg') as img:img.verify()
    for path in B0.glob('*.png'):
        with Image.open(path) as img:img.verify()
    z=folder('C3_AF555',217)
    a=np.load(old/'provisional725/C3_AF555/z0217/geometry.npz')['labels']
    b=np.load(z/'full.npz')['labels']
    for i in [107,132,182]:print('prior ID',i,'mapped labels and overlap pixels',np.unique(b[a==i],return_counts=True))
    t=pd.read_csv(B0/'regression.csv')
    assert len(t)==1482 and (t.tp+t.fp==t['count']).all() and (t.tp+t.fn==t.ref_count).all()
    assert t[(t.ref_count==0)&(t['count']==0)].iou.isna().all()
    assert t[t.ref_count==0].err_count.isna().all()
    print('readback complete')
