"""Run one V3 notebook in a new kernel and persist successful outputs only."""
from pathlib import Path
import sys, os, nbformat
from nbclient import NotebookClient
from jupyter_client import KernelManager
root = Path(__file__).resolve().parents[1]
os.environ['PYTHONDONTWRITEBYTECODE']='1'
name = {'1':'01_dataset_exploration','2':'02_image_preprocessing'}[sys.argv[1]]
path = root/'notebooks'/(name+'_V3.ipynb')
nb = nbformat.read(path,as_version=4)
nbformat.validate(nb)
km = KernelManager(kernel_name='python3')
km.kernel_spec.argv[0]=sys.executable
client = NotebookClient(nb,km=km,timeout=900,resources={'metadata':{'path':str(path.parent)}})
client.on_cell_start=lambda cell,cell_index: print('cell',cell_index+1,flush=True)
client.execute(cleanup_kc=True)
assert all(c.execution_count is not None for c in nb.cells if c.cell_type=='code')
nbformat.validate(nb)
nbformat.write(nb,path)
print('PASS',name)
