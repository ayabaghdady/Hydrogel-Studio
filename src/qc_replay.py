"""Run saved project notebooks in fresh kernels without changing historical outputs."""
from pathlib import Path
import tempfile, sys, os, shutil, time, json, hashlib
import nbformat, psutil
from nbclient import NotebookClient
from jupyter_client import KernelManager
root=Path(__file__).resolve().parents[1]
Q=root/'results/qc_v1'
Q.mkdir(exist_ok=True,parents=True)
os.environ['PYTHONDONTWRITEBYTECODE']='1'
os.environ['MPLBACKEND']='Agg'
def run(path):
    stamp=hashlib.sha256(path.read_bytes()).hexdigest()
    start=time.perf_counter()
    with tempfile.TemporaryDirectory(dir=Q) as td:
        tmp=Path(td)
        n=nbformat.read(path,4)
        nbformat.validate(n)
        phase=int(path.name[:2])
        code=f"import sys; sys.path.insert(0,{str(root/'src')!r})\nfrom pathlib import Path\n"
        if phase<=2:
            code+=f"import phase1_v3; phase1_v3.OUT=Path({td!r})"
        elif phase<=6:
            method=path.name.split('_')[1]
            src=root/'results/phase2_v3'/method
            for f in src.rglob('*'):
                if f.suffix in ('.csv','.png','.json'):
                    q=tmp/method/f.relative_to(src)
                    q.parent.mkdir(exist_ok=True,parents=True)
                    shutil.copyfile(f,q)
            code+=f"import p2_data; p2_data.D=Path({td!r})"
        n.cells.insert(0,nbformat.v4.new_code_cell(code))
        km=KernelManager(kernel_name='python3')
        km.kernel_spec.argv[0]=sys.executable
        client=NotebookClient(n,km=km,timeout=1800,resources={'metadata':{'path':str(path.parent)}})
        print('Running',path.name,flush=True)
        client.execute(cleanup_kc=True)
        del n.cells[0]
        codes=[c for c in n.cells if c.cell_type=='code']
        assert all(c.execution_count and not any(o.output_type=='error' for o in c.outputs) for c in codes)
        assert hashlib.sha256(path.read_bytes()).hexdigest()==stamp
        if phase>=7:nbformat.write(n,path)
        log=dict(file=path.name,source_file_sha256=stamp,cells=len(codes),images=sum('image/png' in o.get('data',{}) for c in codes for o in c.outputs),
                 seconds=time.perf_counter()-start,status='PASS',cached=phase>=3)
        (Q/(path.stem+'.json')).write_text(json.dumps(log,indent=2))
        print(log,flush=True)
if __name__=='__main__':
    for p in sorted((root/'notebooks').glob('*.ipynb')):
        if p.name[:2] in sys.argv[1:] and ('_V3.' in p.name or '_QC.' in p.name):run(p)

