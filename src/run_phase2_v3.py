"""Run the four Phase 2 notebooks with a fresh project kernel for each."""
from pathlib import Path
import sys,os,nbformat
from nbclient import NotebookClient
from jupyter_client import KernelManager
root=Path(__file__).resolve().parents[1]
os.environ['PYTHONDONTWRITEBYTECODE']='1'
os.environ['MPLBACKEND']='Agg'
for i,method in enumerate(['Sobel','Canny','Otsu','Watershed'],3):
    if len(sys.argv)>1 and method not in sys.argv[1:]:continue
    path=root/'notebooks'/f'{i:02}_{method}_segmentation_V3.ipynb'
    nb=nbformat.read(path,4)
    nbformat.validate(nb)
    km=KernelManager(kernel_name='python3')
    km.kernel_spec.argv[0]=sys.executable
    client=NotebookClient(nb,km=km,timeout=1800,resources={'metadata':{'path':str(path.parent)}})
    print('Running',method,flush=True)
    client.execute(cleanup_kc=True)
    nbformat.validate(nb)
    assert all(c.execution_count and not any(o.output_type=='error' for o in c.outputs) for c in nb.cells if c.cell_type=='code')
    assert sum('image/png' in o.get('data',{}) for c in nb.cells for o in c.get('outputs',[]))>=10
    nbformat.write(nb,path)
    print('PASS',method,flush=True)
