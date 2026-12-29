"""Domain provenance is an explicit acquisition input. Never infer it from intensity or labels."""
from studio.sel_distance import *
def classify(ids,valid):
    if ids.shape!=valid.shape or valid.dtype!=bool:raise ValueError('Registered boolean support required')
    outside=np.zeros(int(ids.max())+1,bool)
    outside[ids[~valid]]=True
    touches=np.zeros_like(outside)
    touches[ids[valid&~ndi.binary_erosion(valid)]]=True
    flags=np.where(outside,2,touches.astype('B'));flags[0]=0
    return np.where(flags[ids]==0,ids,0),flags[ids]
def test():
    out=[];labels=[];cases=[]
    for r in gates.itertuples():
        m=cat[r.key];st=stack(m,r.z)
        cases.append((r.key,r.z,st[:,(m.Y-512)//2:(m.Y-512)//2+512,(m.X-512)//2:(m.X-512)//2+512].copy()))
    for k,z,st in cases:
        m=cat[k];raw=run0(st,m)['measured']
        shifted=next(t[1] for t in stress(st,m) if t[0]=='translate')
        valid=np.zeros(st.shape[1:],bool);valid[9:,13:]=True
        d=run0(shifted,m);l=d['measured'];new,status=classify(l,valid)
        assert np.array_equal(new+np.where(status!=0,l,0),l)
        for tag,test0 in [('Modular',l),('Domain',new)]:
            x,y=align(raw,test0,'translate')
            m0=metric(x,y,m.dx)
            out.append(dict(key=k,z=z,method=tag,**m0))
            if tag=='Modular':
                f=pd.read_csv(M/f'{k}_{z}'/'transforms.csv').query("kind=='translate'").iloc[0]
                assert np.allclose([m0[t] for t in ('ref','count','iou')],[f[t] for t in ('ref','count','iou')],equal_nan=True)
        for i in np.unique(l[l>0]):
            q=l==i
            labels.append(dict(key=k,z=z,id=i,artificial_px=(q&~valid).sum(),status=status[q][0],px=q.sum()))
        png(S/f'{k}_{z}_translation.png',np.hstack([overlay(shifted[len(st)//2],t) for t in [l,new]]))
        np.savez_compressed(S/f'{k}_{z}_domain.npz',all_ids=l,measurable=new,flags=status,domain=valid)
    # No segmentation change when no acquisition support has been removed.
    for p in (S/'edt').glob('unseen_*'):
        f=np.load(p/'case.npz');x=f['truth'];assert np.array_equal(classify(x,np.ones_like(x,bool))[0],x)
    df=pd.DataFrame(out);df.to_csv(S/'domain.csv',index=False)
    pd.DataFrame(labels).to_csv(S/'domain_objects.csv',index=False)
    print(df[['key','z','method','ref','count','f1','iou']].to_string(index=False))
if __name__=='__main__':test()

