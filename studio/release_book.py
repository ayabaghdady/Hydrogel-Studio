from studio.backend import *
from nbclient import NotebookClient
import nbformat as nb
def execute(n,title,code):
    b=nb.v4.new_notebook()
    b.cells=[nb.v4.new_markdown_cell('# '+title+'\nResearch outputs only. Native biological accuracy remains unknown.')]
    for s in ["""from pathlib import Path
import os,json,numpy as np,pandas as pd
if Path.cwd().name=='notebooks':os.chdir('..')
from IPython.display import display,Image
from studio.backend import OUT,catalog
D=OUT/'release'
def table(name):return pd.read_csv(D/(name+'.csv'))
def plot(name):display(Image(filename=str(D/(name+'.png')),width=940))
"""]+code:
        b.cells.append(nb.v4.new_code_cell(s))
    NotebookClient(b,timeout=240,kernel_name='python3').execute()
    nb.write(b,Path('notebooks')/(n+'.ipynb'));print(n,flush=True)
execute('19_Release_sections','Full native sections and blind noise tests',[
"""planes=table('planes');obs=table('sections')
assert len(planes)==725 and obs.uid.is_unique and len(obs)==planes.eligible.sum()
display(table('totals'),planes.query('eligible==0'))
plot('depth')""",
"""from studio.production import unpack
q=np.load(D/'C1_DsRed/section0.npz')
l=unpack(q,'instances');v=unpack(q,'state')
print('Measured DsRed area in square micrometers', (v==1).sum()*catalog()['C1_DsRed']['dx']**2)
display(table('dsred').groupby('status').px.describe())
display(Image(filename=str(D/'C1_DsRed/overlay0.jpg'),width=850))""",
"""s=table('scores')
display(s.query("native==False and dim==2 and mode=='auto' and rate==0").round(4))
display(table('full_probe').query("rate==10").groupby(['method','key'])[['f1','iou','err_count']].mean())
plot('methods');plot('psnr')""",
"""print('The gate is retained. Native comparisons are against each method’s own clean output.')
display(table('critical').groupby(['dim','native','status']).size())
display(pd.read_csv('results/modular_audit/gates.csv'))"""])
execute('20_Release_networks','Disk-backed networks and morphology',[
"""from studio.stack_view import global_ids
from studio.final_engine import test
test()
summaries=[]
for key,m in catalog().items():
    if m['Z']==1:continue
    p=D/key
    rec=json.loads((p/'checked.json').read_text())
    t=pd.read_csv(p/'components.csv')
    assert np.isfinite(t.anisotropy).all() and len(t)==rec['components']
    ids=global_ids(p,m['Z']//2,dict(np.load(p/'graph.npz')))
    assert ids.max()<=len(t)
    summaries.append(rec)
    display(t.groupby('state').volume_um3.agg(['count','sum','median']))
    plot(key)
display(pd.DataFrame(summaries))""",
"""a=table('network_test')
display(a.groupby(['native','mode','rate'])[['f1','dice','space_iou','porosity_error']].agg(['mean','count','std']))
print('A connected network is not an individual pore. Counts refer to six-connected low-signal components.')"""])
