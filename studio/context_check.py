"""Hold the large ROI signal threshold fixed to isolate changes due to clipping."""
from studio.backend import *
from studio.slabs import stitch
p=OUT/'recovery'
rows=[]
for k in list(catalog())[2:]:
    for rate in (0,5,10):
        large=np.load(p/f'wide_{k}_{rate}.npz')
        small=np.load(p/f'trace_{k}_{rate}.npz')
        crop=np.s_[8:25,48:144,48:144]
        b=~large['material'][crop]
        if not rate:assert np.array_equal(large['raw'][crop],small['raw'])
        reach=nd.binary_propagation(np.zeros_like(b),mask=b,border_value=1)
        full=large['networks'][crop]>0
        assert not (full&~reach).any()
        rows.append(dict(key=k,rate=rate,full_open=full.sum(),clip_open=reach.sum(),only_crop=(reach&~full).sum(),full_parent_count=nd.label(b&~full)[1],clip_parent_count=nd.label(b&~reach)[1],wide_void=b.sum(),small_void=(~small['material']).sum()))
pd.DataFrame(rows).to_csv(p/'context.csv',index=False)
print(pd.DataFrame(rows).to_string(index=False))
for seed in range(10):
    mask=np.random.default_rng(seed).random((27,40,44))>.66
    for step in (1,5,8,13):
        a,n=stitch(mask,step);assert np.array_equal(a,nd.label(mask)[0])
print('40 exact seam comparisons')
