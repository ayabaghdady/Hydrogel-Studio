"""Only in-memory test patterns. No training on simulated human labels."""
from semantic_round2 import *
from copy import deepcopy
for t in fields[2:]:
    q=pd.read_csv(O/'queue.csv')
    row=q[(q.name==t['name'])&(q.priority==1)].iloc[0]
    start=int(row.y*1024+row.x)
    d=dict(t,schema=1,status='draft',reviewer='test',assistedRound='active01',
        rfSemantic=dict(policy='manual-pixel-v1',runs=[[start,1,1],[start+1,1,2]]),
        runs=[[start+2,1,4,0],[start+3,1,1,0],[start+4,1,1,10]],
        reviewV2=dict(partial=[[start+3,1]],owner=[[start+4,1,1]],reviewed={'0':True,'3':True}))
    a=labels(d,t)
    assert np.count_nonzero(a)==2 and list(a.ravel()[start:start+5])==[1,2,0,0,0]
    for k in range(6):
        bad=deepcopy(d)
        if k==0:bad['reviewV2']['reviewed']['3']=False
        if k==1:bad['reviewV2']['owner']=[[start,1,1]]
        if k==2:bad['runs']=[[start,1,4,0]]
        if k==3:bad['reviewV2']['partial']=[[start,1]]
        if k==4:bad['rfSemantic']['runs']=[[start,1,4]]
        if k==5:bad['sha']='wrong'
        try:labels(bad,t)
        except ValueError:continue
        raise AssertionError(k)
print('Passed semantic selection and 18 negative tests')
xs,ys=baseline()
rf=np.load(O/'forest.npy')
assert np.array_equal(fit(np.concatenate(xs),ys,seed),rf)
print('Existing Round 1 forest reproduced exactly in memory')
for t in fields:
    q=np.load(O/(t['name']+'.npz'))['context']
    for row in metrics(q,t,1,'Forest'):
        expected=pd.read_csv(O/'sensitivity.csv')
        r=expected[(expected.name==t['name'])&(expected.threshold==row['threshold'])].iloc[0]
        assert row['enclosed']==r.enclosed and np.isclose(row['occupancy'],r.fraction)
print('All 15 original sensitivity rows reproduced')
main()
