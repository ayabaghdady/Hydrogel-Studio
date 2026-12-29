"""Execute the bounded trial analysis and inventory from the project root."""
from pathlib import Path
import nbformat as nb
from nbclient import NotebookClient
q=Path('results/studio/submission')
dest=Path('notebooks/21_Targeted_stability.ipynb')
m,c=nb.v4.new_markdown_cell,nb.v4.new_code_cell
book=nb.v4.new_notebook(cells=[
m('# Targeted regression decision\nRecompute comparisons from paired trial records. Synthetic labels support accuracy estimates only on the simulator. Native results measure reproducibility against each method’s own clean output.'),
c("""import os, hashlib, json
from pathlib import Path
import pandas as pd
from IPython.display import display,Image
if Path.cwd().name=='notebooks': os.chdir('..')
q=Path('results/studio/submission')
def table(name): return pd.read_csv(q/(name+'.csv'))
manifest=json.loads((q.parent/'release/manifest.json').read_text())
assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==v for p,v in manifest.items())
a=table('metrics')
assert len(a)==780 and a.groupby(['native','key','rate','mode','rep']).method.nunique().eq(3).all()
print(len(manifest),'release hashes verified',len(a),'observations')
display(table('summary').query("native==False and mode=='auto' and rate==0").set_index('method').T)"""),
m('Refinement alone improves edge coincidence but worsens perimeter error. Adding enclosed basins recovers three synthetic matches at the cost of one additional false positive.'),
c("""b=table('full_check').query('seed!=0')
assert len(b)==30 and b.groupby(['key','seed']).method.nunique().eq(3).all()
display(b.groupby('method')[['f1','iou','err_count','err_occupancy']].mean())
display(table('noise_events'),table('ellipse_control'),table('final_native'))
display(Image(filename=str(q/'dsred_additions.jpg'),width=900))"""),
m('The added DsRed regions need independent confirmation. The native stability test does not support replacing Modular.'),
c("""display(table('crossings').head(20),Image(filename=str(q/'psnr.png'),width=950))
v=pd.read_csv(q/'volume_missing.csv',header=[0,1],index_col=[0,1,2])
v.columns=['_'.join(t) for t in v.columns]
display(v.reset_index().query('rate==10'))
display(table('tracks'),Image(filename=str(q/'depth.png'),width=900))
for k in table('tracks').key: display(Image(filename=str(q/k/'linked.png'),width=850))"""),
m('Track IDs stop at ambiguous branches. Empty reference volumes cannot define relative errors. Changes in connectivity with depth can reflect intensity threshold sensitivity.')])
NotebookClient(book,timeout=180,kernel_name='python3').execute()
nb.write(book,dest)
files=[Path('studio')/(s+'.py') for s in 'associate refinement refine_dev anomalies paired_refine final_panels submission_check track_panels submission_report submission_book'.split()]
index=q/'FILES.txt'
index.write_text('\n'.join(sorted({str(p) for p in files+[index,dest]+list(q.rglob('*')) if p.is_file() or p==index})),encoding='utf8')
print(dest, len(index.read_text().splitlines()))
