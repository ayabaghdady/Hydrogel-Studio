"""Execute in fresh kernels using project root."""
from pathlib import Path
import nbformat as nb
from nbclient import NotebookClient
init="""from pathlib import Path
import os, pandas as pd, numpy as np
from IPython.display import display,Image
if Path.cwd().name=='notebooks': os.chdir('..')
from studio import backend as B
root=B.OUT
def csv(p):return pd.read_csv(root/p)
def plot(p):display(Image(filename=str(root/p),width=860))
display(csv('audit/catalog.csv')[['key','X','Y','Z','bits','dx','dz','min','max']])"""
def book(name,title,steps):
    b=nb.v4.new_notebook()
    b.cells=[nb.v4.new_markdown_cell('# '+title+'\nExperimental. Independent biological accuracy is unknown.'),nb.v4.new_code_cell(init)]
    for text,code in steps:b.cells.extend([nb.v4.new_markdown_cell(text),nb.v4.new_code_cell(code)])
    NotebookClient(b,timeout=240,kernel_name='python3').execute()
    nb.write(b,Path('notebooks')/(name+'.ipynb'))
    print(name,flush=True)
book('17_Studio_2D','Native sections and candidate screening',[
('## Fresh CZI inference\nModular is the retained development baseline. Clean self-comparison is only a sanity check.',"""d=B.run('C1_DsRed',0,method='Modular')
display(d['summary'],d['table'].head())
assert d['table'].px.min()>1"""),
('## Matched synthetic comparison\nNew geometry draws with shared simulation assumptions. TP requires one-to-one IoU at least 0.5. Inputs share blind preprocessing before method-specific processing.',"""p=csv('science/paired_summary.csv')
assert len(p)==98
display(p.query('rate==0').round(3))
display(p.pivot(index='method',columns='rate',values='f1').round(3))
plot('science/matches.png')"""),
('## Full-field stability\nFewer detections can make stability misleading. Inspect both retained count and error before adopting ML.',"""f=csv('science/full.csv')
display(f.groupby(['method','rate']).agg({'count':'sum','f1':['mean','std'],'iou':'mean','err_count':'mean'}))
display(pd.read_csv('results/modular_audit/gates.csv'))
plot('science/noise.png')"""),
('## Measurement limits\nAbove at baseline means the clean error already exceeded 10%. No interpolation.',"""display(csv('science/crossings.csv').groupby(['native','method','status']).size())""")])
book('18_Studio_3D','Volumetric detection and noise',[
('## Recompute calibrated native ROI\nNative sampling. A face connection does not identify exterior.',"""from studio.volume import run
from studio.backend import read
m=B.catalog()['C3_AF555']
a=np.stack([read('C3_AF555',z)[976:1072,976:1072].copy() for z in range(209,226)])
d=run(a,(m['dz'],m['dy'],m['dx']),m['peak'])
display(d['summary'],d['table'])
plot('volume/sections.png')"""),
('## Stability and synthetic accuracy\nThree related phantoms share geometry. Empty references cannot establish reliability.',"""s=csv('volume/scores.csv')
assert len(s)==168
display(s.query("mode=='blind'").groupby(['kind','rate'])[['dice','f1','volume_error']].agg(['mean','count','std']))
plot('volume/noise.png')"""),
('## First observed crossings and transformed references\nA cropped connected network can leave no eligible enclosed objects.',"""display(csv('volume/crossings.csv').head(24),csv('volume/transforms.csv'))""")])
