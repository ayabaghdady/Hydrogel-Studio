from phys_books import *
from final_model import F
setup="""from pathlib import Path
import sys
import pandas as pd
import numpy as np
from PIL import Image
root=next(p for p in (Path.cwd(),*Path.cwd().parents) if (p/'src/final_model.py').exists())
import os
os.chdir(root)
sys.path.insert(0,str(root/'src'))
from final_hold import F,freeze_rules,simulate,prediction,cat,fields,directory,measure,assess
freeze_rules()
read=lambda name:pd.read_csv(F/(name+'.csv'))
def show(file):
    im=Image.open(F/file)
    im.thumbnail((1300,1250))
    display(im)
"""
books={'01_Improvement':[
'# Adaptive classical detection | development only\nPreviously seen benchmark fields are used for diagnostics, with no downstream parameter search. This notebook replays the locked detector on one development field per acquisition.',
setup+"""fp=read('false_positives')
display(fp.groupby(['method','tag']).pixels.agg(['size','median']))
display(read('dev').round(3))""",
'## Direct repetition\nRecompute from the archived development input. Check identities and area overlap against ablation.csv.',
"""records=[]
for j,t in enumerate(fields):
    path=directory((j,-1));m=cat[t['key']]
    with np.load(path/'case.npz') as data:
        gt=data['truth']
        labels=prediction(data['native'],m)
        rec=assess(gt,labels,m,dict(case=path.name))
    prior=read('ablation')
    expected=prior[(prior.case==path.name)&(prior.method=='Adaptive')&(prior.rate==0)].iloc[0]
    assert rec['tp']==expected.tp and np.isclose(rec['iou'],expected.iou)
    records.append(rec)
display(pd.DataFrame(records)[['case','tp','fp','fn','f1','iou','err_total_area']])""",
'## Interpretation\nNeck-based splitting improves instance separation. The additional verification score did not improve the edge stage on these benchmark scenes. The blind corruption filter was the main contributor under impulse noise. ML was excluded. See freeze.json for the prespecified choice.'],
'02_Validation':[
'# Validation | synthetic accuracy and native stability\nOnly synthetic targets have exhaustive ground truth. Native predictions and sparse agreement cannot supply biological precision or recall.',
setup+"""for j,t in enumerate(fields):
    st,gt,*_=simulate(j,1)
    p=F/'holdout'/(t['key']+'_1')
    with np.load(p/'truth.npz') as data:assert np.array_equal(data['labels'],gt) and np.array_equal(data['st'],st)
    with np.load(p/'clean.npz') as data:assert np.array_equal(prediction(st,cat[t['key']]),data['Adaptive'])
display(read('clean')[['method','tp','fp','fn','precision','recall','f1','iou','dice','splits','merges']])
show('holdout.jpg')""",
'## Uncertainty and geometry\nPaired scene bootstrap within channel. Shared-object geometry is conditional on successful detection.',
"""display(read('intervals').query("mode=='auto' and rate in [0,10]"))
display(read('paired_geometry'))
display(read('channels').query("method=='Adaptive'")[['key','f1','iou','err_count','err_total_area']])
show('accuracy.png')
show('errors.png')
display(read('critical_summary').query("mode=='auto' and metric in ['count','total_area','mean_perimeter']"))""",
'## Native analysis\nCompare against the same detector on clean images. Counts are 2D sections. Gold QC warnings are diagnostic and never result in silent changes to measured masks.',
"""display(read('native_noise').query("mode=='auto'")[['rate','f1','iou','defined_iou']])
display(read('invariance')[['reference','kind','f1','iou']])
show('methods.png')
d=read('planes')
assert len(d)==725 and not d.duplicated(['key','z']).any()
display(read('configurations'))
show('depth.png')""",
'## Decision\nThe frozen experimental candidate cleared the synthetic rule. Excess native fragments and sensitivity to scale preclude a biological release. Use the per-plane warning and the unchanged physical02 reference for sensitivity checks.']}
def build():
    os.environ['PYTHONDONTWRITEBYTECODE']='1'
    for title,cells in books.items():
        dest=F/(title+'.ipynb')
        if dest.exists():continue
        n=nb.v4.new_notebook(cells=[nb.v4.new_markdown_cell(x) if x.startswith('#') else nb.v4.new_code_cell(x) for x in cells],metadata=dict(kernelspec=dict(name='python3',language='python',display_name='Python 3')))
        km=KernelManager(kernel_name='python3');km.kernel_spec.argv[0]=sys.executable
        NotebookClient(n,km=km,timeout=600,resources={'metadata':{'path':str(dest.parent)}}).execute()
        nb.validate(n)
        assert all(c.execution_count and not any(out.output_type=='error' for out in c.outputs) for c in n.cells if c.cell_type=='code')
        nb.write(n,dest)
        print(dest,flush=True)
if __name__=='__main__':build()
