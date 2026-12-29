"""Build and independently execute V4 notebooks in the project interpreter."""
from v4_review import *
import nbformat as nb,os
from nbclient import NotebookClient
from jupyter_client import KernelManager
os.environ['MPLBACKEND']='Agg'
os.environ['PYTHONDONTWRITEBYTECODE']='1'
md=nb.v4.new_markdown_cell
code=nb.v4.new_code_cell
setup="""from pathlib import Path
import sys
root=next(p for p in (Path.cwd(),*Path.cwd().parents) if (p/'src/seg_v4.py').exists())
sys.path.insert(0,str(root/'src'))
from v4_review import *
from IPython.display import display,Image
def read(name):return pd.read_csv(R/(name+'.csv'))
display(pd.DataFrame(params).T)
print('Calibration only',locked(),e.__file__)"""
notes=['Scaled Sobel derivatives and nonmaximum suppression retain strong gradient ridges. Reconstructed material requires ridge support.','Hysteresis links weak ridges to strong seeds after physical nonmaximum suppression. In 3D only direct axial neighbors link between planes.','The histogram partition uses the predecessor of the next bin edge. Material lies strictly above the scaled threshold.','Physical distance maxima seed the connected candidate mask. Shallow saddles merge at one smoothing sigma. Keep connected support separately from labels.']
def build(i):
    name=(methods[i-3]+'_segmentation' if i<7 else 'Segmentation_QC' if i==7 else 'Morphometry_PSNR_QC')
    path=e.root/'notebooks'/f'{i:02}_{name}_V4.ipynb'
    cells=[md('# '+name.replace('_',' ')+' • V4\nRepresentative recomputation from CZI and controlled inputs. All native identities are provisional. The full experiment tables are supplementary evidence.'),code(setup)]
    if i<7:
        cells+=[md(notes[i-3]+' The 1.60 synthetic multiplier is a transfer test. Empty fields remain failures to establish detection.'),code("method="+repr(methods[i-3])+"\n"+"""rows=[]
for m in cat:
    p=dict(params[m.key],key=m.key)
    a,loc=sample(m,1)
    for kind in ['raw','median','bilateral']:
        r,t=timed(prepare(a,p,kind),p,method,factor=locked()[method])
        d,ell=measure(r,p['dx'],True)
        rows.append(dict(key=m.key,kind=kind,**d,**t))
        if kind=='raw':
            with np.load(R/f'{m.key}_{method}_V4.npz') as prev:
                for k in ['region','edge','labels']:np.testing.assert_array_equal(prev[k],r[k])
display(pd.DataFrame(rows))"""),code("""for m in cat:display(Image(filename=str(R/(m.key+'.png')),width=950))"""),md('Contiguous ZYX crops use measured spacing. Frame contact and axial truncation are retained separately. No inferred closure is allowed.'),code("""out=[]
for m in cat[2:]:
    a,loc=sample(m,1,192,7)
    r,t=timed(a,params[m.key],method,factor=locked()[method])
    assert not r['added'].any() and np.array_equal(r['labels']>0,r['partial']|r['region'])
    out.append(dict(key=m.key,spacing=(m.dz,m.dx,m.dx),closed=nd.label(r['region'])[1],partial=nd.label(r['partial'])[1],accessible=r['accessible'].mean(),**t))
display(pd.DataFrame(out))"""),code("""display(pd.DataFrame([bench(method,'connected',d,locked()[method],False,v) for d in [2,3] for v in ['V3','V4']]))
display(read('alignment').query('method==@method').groupby('transform').region_dice.agg(['count','mean','min']))"""),md('Shared intensity support can yield identical region masks across methods. Compare the edge and instance outputs separately. No candidate count is a real accuracy score.')]
    elif i==7:
        cells+=[md('Recompute rotated shape tests using frozen calibration and check for artificial enclosure.'),code("""df=pd.DataFrame([bench(m,s,d,f,False) for m,f in locked().items() for s in ['ellipse','connected','open'] for d in [2,3]])
display(df)
assert not df.false_seal.any()"""),code("""import qc_tests,unittest
qc_tests.eng=e
result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(qc_tests.Controls))
assert result.wasSuccessful()"""),code("""display(read('extended').groupby('factor').agg({'loss':'mean','false_seal':'sum'}))
display(read('challenge').query("probe=='main'").groupby(['key','dim','mode']).size_bias_pct.agg(['mean','min','max']))
display(read('native').groupby(['key','tag'])['count'].agg(['mean','min','max']))"""),md('The calibration controls use known synthetic shells. Coarse axial sampling and shading test transfer. The single acquisition per configuration limits generalization.')]
    else:
        cells+=[md('Recompute clean masks, direct ellipse fits, and all six matched corruption rates against a known raster ellipse.'),code("""rows=[]
a,t,sp=phantom('ellipse','base')
for rate in [0]+cfg['noise_rates']:
    b=corrupt(a,P['peak'],rate,42)
    for method,f in locked().items():
        r=segment(prepare(b,P,'median'),P,method,factor=f)
        met,ell=measure(r,P['dx'],True)
        rows.append(dict(rate=rate,method=method,psnr=psnr(a,b,P['peak']),error_pct=100*abs(met['area_px2']/(t>0).sum()-1),**met))
        if rate==0 and method=='Otsu':display(pd.DataFrame(ell))
display(pd.DataFrame(rows))"""),code("""a,loc=sample(cat[2],1)
r=segment(a,P,'Otsu',factor=locked()['Otsu'])
display(measure(r,P['dx'],True)[0])
display(read('critical').groupby(['reference','metric','status']).size().to_frame('curves'))"""),md('Area is pixel count times dx². Density uses the entire field. Occupancy counts the union once. Direct fits are diagnostic and πab can differ from empirical area. Critical PSNR uses the first sampled error above 10%. An empty native baseline has undefined relative area drift.')]
    n=nb.v4.new_notebook(cells=cells,metadata=dict(kernelspec=dict(name='python3',language='python',display_name='Python 3')))
    km=KernelManager(kernel_name='python3');km.kernel_spec.argv[0]=sys.executable
    start=time.perf_counter()
    print(path.name)
    try:NotebookClient(n,km=km,timeout=600,resources={'metadata':{'path':str(path.parent)}}).execute()
    except Exception:
        nb.write(n,R/(path.stem+'_failed.ipynb'))
        raise
    nb.validate(n)
    nb.write(n,path)
    checkpoint(path.stem,[path,e.root/'src/seg_v4.py',R/'locked.json'])
    return dict(name=path.name,seconds=time.perf_counter()-start,status='PASS',cells=sum(c.cell_type=='code' for c in n.cells))
if __name__=='__main__':
    for i in [7,8,3,4,5,6]:
        if sys.argv[1:] and str(i) not in sys.argv[1:]:continue
        row=build(i)
        path=R/'execution.csv'
        rows=pd.read_csv(path).to_dict('records') if path.exists() else []
        table('execution',[a for a in rows if a['name']!=row['name']]+[row])
