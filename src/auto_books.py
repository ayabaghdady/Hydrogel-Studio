"""Two analysis notebooks with fresh native computations. No implicit batch inference."""
from auto_stress import *
from jupyter_client import KernelManager
from nbclient import NotebookClient
import nbformat as nb,sys,os
setup="""from pathlib import Path
import sys
root=next(p for p in (Path.cwd(),*Path.cwd().parents) if (p/'src/auto_methods.py').exists())
sys.path.insert(0,str(root/'src'))
from auto_stress import *
from IPython.display import display,Image
def show(name):display(Image(filename=str(D/(name+'.png')),width=1050))
def table(name):return pd.read_csv(D/(name+'.csv'))
display(v.catalog()[['key','X','Y','Z','bits','dx','dz']])"""
books={'11_Automated_supervision_development':[
'# Experimental supervision on native fields\nDevelopment diagnostics only. No human approval is inferred. Use the script order in results/auto01/REPORT.md to regenerate the complete experiment.',setup,
'## Reproduce the supervised fit from original reviews',
"""xs,ys=baseline()
rf=fit(np.concatenate(xs),ys,seed)
assert np.array_equal(rf,np.load(O/'forest.npy'))
print('Reproduced supervised forest from',len(ys),'samples')
display(table('sampled'))""",
'## Recompute physical evidence and both student models\nThe strict joint interior criterion yields very few core samples. The second round is anchored to the original forest. Never treat a teacher vote as a validation label.',
"""teacher=rf
for r in [1,2]:
    add=[];labels=[]
    for t in fields[2:]:
        # Verify stored proposals directly against the native central plane and adjacent planes.
        m=cat[t['key']];p=params[m.key];stack=get(t)
        with np.load(D/(t['name']+'_pseudo'+str(r)+'.npz')) as file:
            mask=file['pseudo_only'];idx=file['sampled']
        for a in stack[::2]:
            rel=smooth(a,p)
            assert np.all(rel[mask==1]<=core.threshold_otsu(rel))
            assert np.all(rel[mask==2]>core.threshold_otsu(rel))
        X=predictors(stack[1],p,1,m.peak)
        add.append(X.reshape(-1,len(names))[idx]);labels.extend(mask.ravel()[idx])
    teacher=fit(np.concatenate(xs+add),ys+labels,seed)
    assert np.array_equal(teacher,np.load(paths['Semi'+str(r)]))
    print('Reproduced iteration',r,len(labels))
display(table('score_shift').pivot(index='name',columns='method',values='above_half'))
show('overview')""",
'## Interpretation\nMatched 2D classification changed but fragmentation remains. Quantiles and model outputs measure selection pressure, not truth. The two acquisition groups were both exposed to development.'],
'12_Native_stability_and_morphometry':[
'# Independent method comparison and release decision\nAll quantities refer to candidates. Positive IDs are provisional.',setup,
'## Recompute locked classical masks on original crops',
"""for t in fields:
    m=cat[t['key']];p=prepare(get(t),m,core.methods)
    for k in core.methods:
        f=locked(t)[k]
        d=segment(p,k,f['f'],m,neck=f['neck'])
        with np.load(D/(t['name']+'_'+k+'.npz')) as old:assert np.array_equal(d['labels'],old['labels'])
display(table('all_methods').pivot(index='name',columns='method',values='n'))
show('context')""",
'## Stability, count changes and six impulse rates',
"""from auto_release import verify
status=verify()
print(status)
display(table('matched_stability'))
show('stability');show('noise')
display(table('psnr_brackets'))""",
'## Scope and geometry\nThe closed contour fit is a shape descriptor only. Partial channels remain unresolved. Neither candidate density nor ellipse area is an estimate of actual specimen porosity.',
"""from auto_views import measure
t=fields[1]
with np.load(D/(t['name']+'_'+winner(t)+'.npz')) as f:
    det,curves=measure(f['labels']*f['resolved'],t['dx'])
display(pd.DataFrame(det))
show('axial');show('signal');show('escape')
display(table('volume_ablation'))
show('volume')""",
'## Decision\nThe release checks failed. The weak-wall and wider-context trials are follow-up hypotheses and cannot retroactively qualify the locked detectors.']}
def run():
    os.environ['PYTHONDONTWRITEBYTECODE']='1'
    for title,cells in books.items():
        dest=root/'notebooks'/(title+'.ipynb')
        if dest.exists():continue
        n=nb.v4.new_notebook(cells=[nb.v4.new_markdown_cell(x) if x.startswith('#') else nb.v4.new_code_cell(x) for x in cells],metadata=dict(kernelspec=dict(name='python3',language='python',display_name='Python 3')))
        km=KernelManager(kernel_name='python3');km.kernel_spec.argv[0]=sys.executable
        NotebookClient(n,km=km,timeout=600,resources={'metadata':{'path':str(dest.parent)}}).execute()
        nb.validate(n)
        assert all(c.execution_count and not any(out.output_type=='error' for out in c.outputs) for c in n.cells if c.cell_type=='code')
        nb.write(n,dest)
        print(dest,flush=True)
if __name__=='__main__':run()
