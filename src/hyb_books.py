"""Fresh kernel verification of the pre-annotation scope."""
from hyb_audit import *
import nbformat as nb,time
from jupyter_client import KernelManager
from nbclient import NotebookClient
os.environ['PYTHONDONTWRITEBYTECODE']='1'
os.environ['MPLBACKEND']='Agg'
setup="""from pathlib import Path
import sys
root=next(p for p in (Path.cwd(),*Path.cwd().parents) if (p/'src/hyb_audit.py').exists())
sys.path.insert(0,str(root/'src'))
from hyb_classical import *
from IPython.display import display,Image
meta=v.catalog()
display(meta[['key','objective','date','bits','Z','dx','dz']])"""
books={'09_Machine_Learning_Pore_Detection':[
'# Native pore detection • annotation preparation\nDevelopment fields only. No expert reference or specimen-independent split is available. Model fitting is intentionally deferred.',setup,
'## Native data audit and review integrity',"""from hyb_annotations import decode
manifest=pd.read_csv(ML/'manifest.csv')
assert set(manifest.role)=={'development_only'}
for m in meta.itertuples():
    for t in manifest[manifest.key==m.key].itertuples():
        path=ML/'native'/(t.name+'.tif')
        assert sha(path)==t.sha
        np.testing.assert_array_equal(tifffile.imread(path),plane(m,int(t.name[-1]))[0])
display(manifest[['name','x','y','z','dx','group','role']])
display(Image(filename=str(ML/'contact.png')))""",
'## Leakage check\nConfig 2 and 2bis share naming and scale. The overlay measures translation similarity. Sample identity requires the acquisition log. Keep paired channels, planes, tiles and variants together.',
"""display(pd.read_csv(ML/'alignment.csv'))
display(Image(filename=str(ML/'alignment.png'),width=800))
print('Potential drafts',len(list((ML/'pending_review').glob('*.npz'))))
print('Supervised fitting disabled pending adjudication and independent specimen assignment.')""",
'## Next review\nOpen results/machine_learning/annotate.html locally. Review sparse semantic labels and complete instance masks separately. Unknown, uncertain and unreviewed pixels are excluded. Compare fluorescence and Brightfield separately before considering pooling. Training-only normalization, validation-only model selection and an external locked test cohort are required for an independent claim.'],
'10_Hybrid_Segmentation_Comparison':[
'# Hybrid comparison • classical prerequisites\nFresh native baseline computation. Probability-assisted experiments await reviewed masks. No predicted regions are labels.',setup,
'## Physical context and candidate topology\nFilter locally with finite halos, then threshold and connect on the assembled field. The independent edge and signal branches preserve all sizes.',
"""rows=[]
for m in meta.itertuples():
    p=params[m.key]
    a,_=plane(m,0)
    x=smooth(a,p)
    np.testing.assert_array_equal(x,smooth(a,p,True))
    with np.load(H/(m.key+'_0.npz')) as saved:
        for method,b in barriers(x,p)[0].items():
            r,d=topology(b,p,method=='Watershed')
            np.testing.assert_array_equal(r['labels'],saved[method+'_labels'])
            rows.append(dict(key=m.key,method=method,**d))
display(pd.DataFrame(rows))""",
"""for key in params:display(Image(filename=str(H/(key+'.png')),width=1050))""",
'## Failure cases\nEvery ID is provisional. A small isolated dark pixel can generate an ID. Open regions can be internal channels or exterior. Compare component sizes and saddle sensitivity before inferring bodies.',
"""display(pd.read_csv(H/'sizes.csv').groupby('method')[['ids','one_pixel']].sum())
display(pd.read_csv(H/'classical.csv').query("method=='Watershed'")[['key','field','components','IDs_0.5','IDs_1','IDs_2']])""",
'## Pending comparisons\nCompare identical held-out regions only after annotation. Sobel and Canny provide different boundary support, Otsu a signal partition and Watershed alternate instance proposals. Preserve an unpartitioned network. No supervised performance, critical biological PSNR or volume estimate is available.']}
def main():
    for name,cells in books.items():
        dest=root/'notebooks'/(name+'.ipynb')
        assert not dest.exists(),dest
        n=nb.v4.new_notebook(cells=[nb.v4.new_markdown_cell(x) if x.startswith('#') else nb.v4.new_code_cell(x) for x in cells],metadata=dict(kernelspec=dict(name='python3',language='python',display_name='Python 3')))
        start=time.perf_counter()
        km=KernelManager(kernel_name='python3');km.kernel_spec.argv[0]=sys.executable
        NotebookClient(n,km=km,timeout=600,resources={'metadata':{'path':str(dest.parent)}}).execute()
        nb.validate(n)
        assert all(c.execution_count and not any(out.output_type=='error' for out in c.outputs) for c in n.cells if c.cell_type=='code')
        nb.write(n,dest)
        stamp(ML,name,[dest,Path(__file__)])
        print(name,'passed',time.perf_counter()-start)
if __name__=='__main__':main()
