"""Execute the paired audit notebook after producing all tables."""
import phys_books as b
b.books={'15_Physical03_correction':[
'# Evidence-supported section audit\n725 native planes. All measurements are provisional. This notebook requires the physical02 and physical03 products. Recomputes one representative native segmentation and audits all plane counts.',
"""from pathlib import Path
import sys
import pandas as pd
import numpy as np
from PIL import Image
root=next(p for p in (Path.cwd(),Path.cwd().parent) if (p/'src/p3_model.py').exists())
sys.path.insert(0,str(root/'src'))
from p3_model import signal,stack,cat,R
read=lambda n:pd.read_csv(R/(n+'.csv'))
def show(name):
    im=Image.open(R/name)
    im.thumbnail((1200,1400))
    display(im)
d=read('comparison')
assert len(d)==725 and d.raw_sha.eq(d.raw_sha_02).all()
assert (d.objects_02+d.recovered-d.downgraded==d.objects).all()
display(read('summary').round(3))
show('methods.png')""",
'## Native reproduction and uncertainty\nCompare a fresh C3 mask to the saved mask, including all three disputed sections.',
"""m=cat['C3_AF555']
result=signal(stack(m,217),m)
stored=np.array(Image.open(R/'provisional725/C3_AF555/z0217/mask.png'))
assert np.array_equal(result['body'],stored==1)
display(result['ev'].query('id in [107,132,182]'))
display(read('registration'))
show('pair.png')
show('diagnostic.png')
display(read('transitions').query('298<=z<=300'))""",
'## Clean-reference robustness\nUndefined measurements remain missing. Crossing tables use input dB. Inspect critical.csv for processed dB and censored cases.',
"""display(read('stability'))
display(read('crossing_db').round(2))
display(read('collapse'))
display(read('c3_perimeter'))
show('errors.png')""",
'## Connectivity\nThe left column samples planar predictions. The remaining panels use the preserved six-connected volume graph, including intersections with planar hypotheses. Point density does not estimate volume fraction.',
"""show('volumes.png')"""]}
if __name__=='__main__':b.build()
