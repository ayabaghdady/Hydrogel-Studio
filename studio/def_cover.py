import os
for v in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[v]='1'
from studio.sel_distance import *
from auto_methods import prepare,segment
from final_hold import locked
cv2.setNumThreads(1)
F=OUT/'definitive'
names=['Sobel','Canny','Otsu','Watershed']
def compute(st,m,methods):
    pre=prepare(st,m,methods)
    lock=locked(dict(key=m.key))
    for k in methods:
        w=lock[k]
        d=segment(pre,k,w['f'],m,1,w['neck'])
        l,t,loops=eligible(d['labels']*d['body'],m.dx,sampling(m)[2])
        yield k,d,l,t,loops
def plane(job):
    key,z=job;m=cat[key];p=F/'classical'/key/str(z);p.mkdir(parents=True,exist_ok=True)
    done=p/'done.json'
    if done.exists():return json.loads(done.read_text())
    with np.load(D/key/f'in{z}.npz') as u:st=u['clean'][None]
    rows=[]
    for k,d,l,t,loops in compute(st,m,names):
        if len(t):
            assert t.px.sum()==np.count_nonzero(l)
            t['eccentricity']=np.sqrt(np.maximum(0,1-(t.b/t.a)**2))
        t.to_csv(p/(k+'.csv'),index=False)
        np.savez_compressed(p/(k+'.npz'),labels=d['labels'],measured=l,opened=np.packbits(d['opened']),**loops)
        rows.append(dict(key=key,z=z,method=k,count=len(t),density_mm2=len(t)*1e6/(l.size*m.dx*m.dy),occupancy=float((l>0).mean()),area_um2=float((l>0).sum()*m.dx*m.dy),sha256=hash_array(l)))
    tmp=p/'done.tmp';tmp.write_text(json.dumps(rows));tmp.replace(done)
    return rows
if __name__=='__main__':
    jobs=[(k,z) for k,m in cat.items() for z in range(m.Z)]
    rows=[]
    with ProcessPoolExecutor(5) as pool:
        for i,r in enumerate(pool.map(plane,jobs)):
            rows+=r
            if i%50==0:print(i,flush=True)
    pd.DataFrame(rows).to_csv(F/'classical.csv',index=False)
