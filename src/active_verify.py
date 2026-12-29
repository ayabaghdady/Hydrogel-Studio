"""Bounded integrity checks. No fitting and no full-frame model inference."""
from active_native import *
from PIL import Image
from unittest.mock import patch
import active_native as pipeline
jobs=list(schedule())
assert len(jobs)==len(set((j['source'],j['C'],j['z']) for j in jobs))==725
assert pd.DataFrame(jobs).equals(pd.read_csv(ML/'paired_review/planned_planes.csv'))
results=[]
for t in fields:
    name=t['name'];m=cat[t['key']];p=params[m.key]
    data=json.loads((O/(name+'.js')).read_text().split('=',1)[1][:-1])
    with np.load(O/(name+'.npz')) as file:q=file['context']
    assert np.max(np.abs(np.frombuffer(base64.b64decode(data['score']),np.uint8).reshape(q.shape)/255-q))<.002
    for method in ('Forest','Hybrid'):
        a=np.zeros(q.size,'i')
        for start,n,id in data['methods'][method]['runs']:
            assert not a[start:start+n].any()
            a[start:start+n]=id
        if method=='Forest':assert np.array_equal(a.reshape(q.shape)>0,q>.5)
        assert np.unique(a).size-1==data['methods'][method]['count']
    # Native 96-square smoke test of cache, stack limits and output callback.
    z=t['z'];zlist=[z] if m.Z==1 else [0,z,m.Z-1]
    sub=[j for j in jobs if j['key']==t['key'] and j['z'] in zlist]
    cached={}
    def read(m,k):
        assert 0<=k<m.Z
        if k not in cached:cached[k]=real(native,k)[t['y']+460:t['y']+556,t['x']+460:t['x']+556].copy()
        return cached[k]
    native=m;real=v.read_one
    model=np.load(O/'forest.npy')
    def check(job,score):
        assert score.shape==(96,96) and np.isfinite(score).all()
        if job['z']==z:
            stack=[cached[z]] if m.Z==1 else [cached[i] for i in [z-1,z,z+1]]
            np.testing.assert_allclose(score,predict(model,m,stack)[1],atol=1e-6)
        results.append((name,job['z'],'pass'))
    with patch.object(v,'read_one',read),patch.dict(cat,{m.key:m._replace(X=96,Y=96)}):
        full_stream(model,check,sub)
    for reason in data['queries']:assert 64<=reason['x']<=960 and 64<=reason['y']<=960
    if r:=next((x for x in files if x.startswith(name)),None):
        assert sha(root/'data/annotations'/r) in pd.read_csv(O/'training.csv').sha256.values
pd.DataFrame(results,columns=['field','z','status']).to_csv(O/'stream_tests.csv',index=False)
print(len(results),'native window smoke checks, 725 planned jobs')
