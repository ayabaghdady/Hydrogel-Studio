"""Aggregate completed evidence. Never recompute segmentation in the report."""
from v4_review import *
import nbformat,re
from PIL import Image
def read(k):return pd.read_csv(R/(k+'.csv'))
def stats(df,group,metrics,name):
    x=df.groupby(group)[metrics].agg(['count','mean','std','min','max'])
    x.columns=['_'.join(c) for c in x.columns]
    return table(name,x.reset_index())
def summarize():
    for name,n in dict(native=376,extended=264,evaluation=64,challenge=198,controls=180,alignment=240,volumes=84,impulse=1176,critical=840,paired_volume=24,points=30,execution=6).items():
        assert len(read(name))==n,name
    d=read('impulse')
    assert d.groupby(['key','seed','rate']).noise_hash.nunique().max()==1
    assert set(d.rate)=={0,*cfg['noise_rates']}
    for path in (e.root/'notebooks').glob('*_V4.ipynb'):
        n=nbformat.read(path,4)
        nbformat.validate(n)
        assert all(c.execution_count and not any(o.output_type=='error' for o in c.outputs) for c in n.cells if c.cell_type=='code')
        if path.name.startswith('07'):
            log=''.join(o.get('text','') for c in n.cells for o in c.get('outputs',[]))
            assert 'Ran 18 tests' in log and 'OK' in log
            (R/'tests.txt').write_text(log,encoding='utf8')
    g=read('evaluation')
    g['absolute']=g.size_bias_pct.abs()
    stats(g,['dim','version','method'],['absolute','size_bias_pct','axes_error_pct','count_error','topology_error','instance_f1','dice','boundary_f1','missed','false','splits','merges','seconds'],'geometry_stats')
    stats(d,['key','method','kind','rate'],['error_area_px2','error_count','region_stability','input_psnr','output_psnr'],'noise_stats')
    stats(read('native'),['key','tag','method','kind'],['count','occupancy_pct','wall_pct','network_cc','area_um2','seconds'],'native_stats')
    a=read('alignment')
    for k in ['count','cc','minor','major','area','occupancy','network_cc']:
        a[k+'_delta']=a['actual_'+k]-a['expected_'+k]
    stats(a,['key','method','transform'],['region_dice','wall_dice']+[k for k in a if k.endswith('_delta')],'alignment_stats')
    # Preserve the original matrix and identify current evidence separately.
    q=pd.read_csv(R.parent/'qc_v2/requirements.csv')
    q['prior_evidence']=q.Evidence
    q['review_source']='Prior QC only, see ../qc_v2/requirements.csv'
    q['V4_evidence']=''
    for pattern,source,files in [
        ('PSNR|pepper|impulse|degradation|ground truth','08 • v4_noise.noise_curve and critical','critical.csv, impulse.csv'),
        ('Count per area|area and theoretical|semi-axes|occupancy','08 • qc_native.measure','native.csv, C1_DsRed_Otsu_fits.csv'),
        ('configurations|contrast enhancement','03–06 • sample and prepare','native.csv, controls.csv'),
        ('contour|segmentation|watershed|Sobel|Canny|Otsu','03–07 • seg_v4.detect and bodies','evaluation.csv, challenge.csv'),
        ('volume|volumetric|3D|anisotrop','03–07 • seg_v4.gradient and distance','volumes.csv, paired_volume.csv'),
        ('kernel|runtime|memory','03–08 • v4_books.build','execution.csv, native.csv'),
        ('rotation|translation|equivariance','03–06 • v4_fields.field','alignment.csv'),
        ('sensitivity|threshold','07 • v4_review.tune','extended.csv, native.csv')]:
        hit=q.Requirement.str.contains(pattern,case=False)
        q.loc[hit,['review_source','V4_evidence']]=[source,files]
    table('requirements',q)
    print(g.groupby(['dim','version'])[['size_bias_pct','dice','instance_f1','seconds']].mean())
    print(a.groupby('transform')[['region_dice','wall_dice']].agg(['count','mean']))
    print(read('critical').query("reference=='synthetic' and metric=='error_area_px2'").groupby('kind')[['last_pass_db','first_fail_db']].mean())
    print(read('challenge').query("dim==3 and key=='C2_AF555' and method=='Sobel' and mode=='base'")[['probe','size_bias_pct']])
if __name__=='__main__':summarize()
