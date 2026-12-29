"""Fresh-kernel reconstruction and audit notebooks for the provisional data release."""
from phys_full import *
import nbformat as nb
from nbclient import NotebookClient
from jupyter_client import KernelManager
setup="""from pathlib import Path
import sys
root=next(p for p in (Path.cwd(),*Path.cwd().parents) if (p/'src/phys_full.py').exists())
sys.path.insert(0,str(root/'src'))
from phys_full import *
from IPython.display import display,Image as ShowImage
freeze()
def read(name):return pd.read_csv(R/(name+'.csv'))
def show(name):display(ShowImage(filename=str(R/(name+'.png')),width=1050))
display(v.catalog()[['key','X','Y','Z','dx','dz','NA']])"""
books={'13_Native_725_and_morphometry':[
'# Native research batch • calibrated morphometry\nThis notebook checks all checkpoints and recomputes five native examples. Use the complete batch commands in REPORT.md to run from scratch. No masks are accepted biological labels.',setup,
'## Native acquisition coverage and research flags',
"""from phys_verify import aggregate
aggregate()
planes=read('coverage_flags')
assert len(planes)==725
display(read('configurations'))
display(read('invariance').groupby(['role','key']).agg(passed=('passed','sum'),checks=('passed','size'),mean_iou=('iou','mean'),minimum=('iou','min')))
show('depth')""",
'## Recompute from the original CZI files and verify masks and outlines',
"""test()
for t in fields:
    key=t['key'];z=t['z'];m=cat[key]
    d=signal(stack(m,z),m)
    l=d['labels']*d['body']
    mask=np.array(Image.open(loc(key,z)/'mask.png'))
    assert np.array_equal(mask==1,l>0)
    tab,curves=morphology(l,m.dx)
    with np.load(loc(key,z)/'geometry.npz') as data:
        np.testing.assert_array_equal(data['points'],curves['points'])
    print(key,z,len(tab),'candidate sections')
display(read('morphometry').head())
show('methods');show('small')""",
'## Interpretation\nPersistent sections are four-connected enclosed candidates with cross-scale support. Angular estimates are axial modulo 180 degrees. A fit never changes the empirical mask. Frame contact is ambiguous. The C3 examples show why even an adjacent-slice match does not establish a biological pore.'],
'14_Stability_noise_and_3D':[
'# Stability, shape controls, impulse noise and three-dimensional connectivity',setup,
'## Clean reference versus known synthetic labels',
"""from phys_noise import aggregate as summarize_noise,ps,corrupt,median
summarize_noise()
for t in fields:
    m=cat[t['key']];st=stack(m,t['z']);mid=len(st)//2
    table=read('impulses').query("method=='Persistent' and branch=='median3'")
    for rate in plan['rates']:
        noisy=corrupt(st,m,rate)
        row=table[(table.key==m.key)&(table.rate==rate)].iloc[0]
        np.testing.assert_allclose([row.psnr_input,row.psnr_processed],[ps(st[mid],noisy[mid],m),ps(st[mid],median(noisy)[mid],m)])
display(read('critical').query("method=='Persistent' and metric in ['count','total_area']"))
show('noise');show('errors');show('stress')""",
'## Algorithm comparison\nDetector boundary F1 and reconstructed region IoU have different reference masks. Empty pairs receive zero overlap. The two synthetic intensity regimes have different failure modes.',
"""for f in ['classical_stability','synthetic','synthetic_rim']:
    display(read(f).groupby('method')[['detector_bf','iou','instance_f1']].mean())
show('synthetic');show('synthetic_rim')""",
'## Volumes\nThe full spatial connectivity graph links four-connected plane components through shared XY voxels on adjacent planes. No interpolation creates missing axial information.',
"""from phys_volume import volume_slice,V
for t in fields[2:]:
    key=t['key'];m=cat[key];z=t['z']
    lab=volume_slice(key,z)
    assert np.count_nonzero(lab)==pd.read_csv(V/key/'slices.csv').iloc[z].network_voxels
    print(key,z,lab.shape)
display(read('volumes'));show('volumes')""",
'## Interpretation\nConnectivity is dominated by a frame-connected low-signal component, which may include exterior. The clean-reference failure points are empirical observations under one deterministic noise realization per rate, not a biological detection threshold.']}
def build():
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
if __name__=='__main__':build()
