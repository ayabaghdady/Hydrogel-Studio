import phys_books as b
b.books={'16_Detection_accuracy_and_noise':[
'# Frozen nine-method evaluation\nOnly simulated objects have exhaustive labels. Real images have either sparse development strokes or no reference labels. Each trial uses the same native-resolution image stack across methods.',
"""from pathlib import Path
import sys
import pandas as pd
import numpy as np
from PIL import Image
root=next(p for p in (Path.cwd(),*Path.cwd().parents) if (p/'src/eval_cases.py').exists())
sys.path.insert(0,str(root/'src'))
from eval_metrics import E,case,cat,run_methods,directory,alg,overlap,assign
def read(n):return pd.read_csv(E/(n+'.csv'))
def show(n):
    im=Image.open(E/n)
    im.thumbnail((1300,1500))
    display(im)
# Recompute both a simulation and an original CZI crop, including both frozen forests
for job in [(0,-1),(4,2)]:
    stack,m,metadata=case(job)
    path=directory(job)
    with np.load(path/'case.npz') as data,np.load(path/'raw0.npz') as results:
        assert np.array_equal(data['native'],stack)
        for k,l,edge in run_methods(stack,m):
            assert np.array_equal(l,results[k])
            if job[1]<0:print(k,len(assign(*overlap(data['truth'],l)[:3],.5)),'matched')
scores=read('scores')
assert len(scores)==5166
display(read('clean').round(3))""",
'## Synthetic accuracy\nGreen matched predictions, red unmatched predictions, blue missed reference boundaries. Violet marks partial objects on the truth panel. Complete sections use an IoU threshold of 0.50. Object precision pools detections. Pixel IoU averages images.',
"""show('C1_Bright_sim1/plate.jpg')
show('C3_AF555_sim3/plate.jpg')
display(read('by_channel').query("mode=='raw' and rate==0")[['key','method','tp','fp','fn','f1','iou','boundary_f1']])
show('accuracy.png')""",
'## Measurement robustness\nUndefined values are excluded. Ellipses use a constrained fit on the outer loop. Perimeters include internal holes. A clean error above 10% is baseline bias and cannot identify a noise threshold.',
"""show('measurement.png')
display(read('critical').groupby(['reference','status']).size())
display(read('noise').query("rate==1")[['method','mode','precision','recall','f1','iou','err_count','err_total_area']])""",
'## Native evidence\nShared detections are teal. Gold and blue identify disagreements. Orange shows other classical hypotheses and violet indicates frame connectivity. No image here supplies an independent biological label.',
"""show('review.jpg')
display(read('sparse').round(3))
display(read('native').query("rate==5")[['method','mode','iou','defined_iou','err_count']])"""]}
if __name__=='__main__':b.build()
