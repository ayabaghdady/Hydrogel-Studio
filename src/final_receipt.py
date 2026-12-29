"""Final numerical, atlas and notebook readback."""
from final_full import *
import gzip,nbformat
def check():
    freeze_rules()
    for path in [F/'01_Improvement.ipynb',F/'02_Validation.ipynb']:
        n=nbformat.read(path,4);nbformat.validate(n)
        assert all(c.execution_count and c.outputs and all(o.output_type!='error' for o in c.outputs) for c in n.cells if c.cell_type=='code')
    planes=pd.read_csv(F/'planes.csv')
    html=(F/'index.html').read_text(encoding='utf8')
    data=json.JSONDecoder().raw_decode(html.split('const data=')[1])[0]
    assert len(data)==725 and set(zip(planes.key,planes.z,planes.objects))==set((r['key'],r['z'],r['objects']) for r in data)
    n=0
    with gzip.open(F/'morphometry.csv.gz') as stream:
        for part in pd.read_csv(stream,chunksize=50000):
            assert part.uid.is_unique and part.area.gt(0).all()
            n+=len(part)
    assert n==planes.objects.sum()
    for file in ['holdout','stress']:
        a=pd.read_csv(F/(file+'.csv'))
        assert (a.tp+a.fp==a['count']).all() and (a.tp+a.fn==a.ref_count).all()
        assert a[(a.ref_count==0)&(a['count']==0)].iou.isna().all()
        for k in [x for x in a if x.startswith('err_')]:
            ref=a['ref_'+k[4:]]
            np.testing.assert_allclose((a[k[4:]]-ref).abs()/ref.abs().replace(0,np.nan),a[k],equal_nan=True,rtol=1e-5,atol=1e-7)
    for pic in [*F.glob('*.png'),*F.glob('*.jpg'),*(F/'holdout').glob('*/comparison.jpg')]:
        with Image.open(pic) as im:im.verify()
    merged=planes.merge(pd.read_csv(F/'native_overlap.csv'),on=['key','z'],validate='one_to_one')
    assert len(merged)==725
    merged.to_csv(F/'native_comparison.csv',index=False)
    print(merged.groupby('key')[['physical02_count','physical03_count','objects','ellipse_fits','wall_scale_warning','single_pixel']].sum().to_string())
    print(merged.groupby('key')[['occupancy_pct','physical02_occupancy','physical03_occupancy','physical02_iou','physical03_iou']].mean().round(3).to_string())
    (F/'receipt.json').write_text(json.dumps(dict(planes=725,sections=n.item() if hasattr(n,'item') else n,notebooks=2,holdout_records=2100,stress_records=832,approved=0)))
if __name__=='__main__':check()
