"""Paired probe of actual production connectivity rule, distinct from ROI watershed."""
from studio.final_engine import *
from studio.voltest import synth,calc
from studio.backend import psnr
from mod_native import metric
def compute(a,m,mode):
    s=np.array([m.dz,m.dy,m.dx])
    b=filtered(a,m,mode)
    v=np.rint(smooth3(b,s)).astype('uint16')
    t=min(threshold_otsu(v),np.median(v)+4.4478*np.median(abs(v.astype(float)-np.median(v))))
    mask=v<=t
    l,n=nd.label(mask)
    # Verify production registration against the whole-array result for each trial
    layers=[local_cc(q)[1] for q in mask]
    off,g=graph([int(u.max()) for u in layers],[links(u,v) for u,v in zip(layers,layers[1:])])
    gl=np.stack([g[np.where(u,u+off[i],0)] for i,u in enumerate(layers)])
    assert np.unique(gl).size==np.unique(gl.astype('i8')*(n+1)+l).size==np.unique(l).size
    valid=np.zeros(n+1,bool)
    for i,sl in enumerate(nd.find_objects(l),1):
        valid[i]=all(q.start>0 and q.stop<h and q.stop-q.start>1 for q,h in zip(sl,l.shape))
    return l*valid[l],mask,b
if __name__=='__main__':
    rows=[]
    for j,k in enumerate(cat):
        if j<2:continue
        m=cat[k];z=[0,0,124,104,245][j];s=np.array([m.dz,m.dy,m.dx])
        st=stack(m,z,9)[:,602:698,792:888].copy()
        for native in [True,False]:
            a=st
            if not native:a,gt,ch=synth(st,s,827219+j)
            for mode in ('auto','raw'):
                for rate in [0,1,5,10,20,30,50]:
                    for rep in range(2 if rate else 1):
                        seed=201000+rate*100+10*j+rep;b=noisy(a,m,rate,seed)
                        l,mask,v=compute(b,m,mode)
                        if not rate:ref,y=(l,mask) if native else (gt,(gt>0)|ch)
                        r=calc(ref,l,s)
                        rows.append(dict(key=k,native=native,rate=rate,seed=seed,mode=mode,space_iou=(mask&y).sum()/(mask|y).sum(),porosity_error=abs(mask.mean()-y.mean())/y.mean() if y.any() else np.nan,input_db=psnr(a,b,m.peak),db=psnr(a,v,m.peak),**r))
        print(k,flush=True)
    t=pd.DataFrame(rows);t.to_csv(D/'network_test.csv',index=False)
    print(t.query("mode=='auto' and rate in [0,5,10]").groupby(['native','rate'])[['f1','dice','space_iou','porosity_error']].mean())
