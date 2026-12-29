"""One limited development trial, independent of final synthetic cases."""
from studio.qa_runs import *
from studio.refinement import evidence
from mod_native import metric
def candidate(st,m):
    dx,s,r=sampling(m);h=filtered(st,m,'auto')
    if m.key=='C3_AF555':
        # Reconstruct only blind-flagged rail samples using a normalized physical Gaussian.
        for a,b in zip(st,h):
            good=((a!=0)&(a!=m.peak)).astype('f')
            changed=(good==0)&(a!=b)
            weight=blur(good,s);mask=changed&(weight>0)
            b[mask]=np.rint(blur(a*good,s)[mask]/weight[mask])
        return run0(h,m,mode='raw')['measured']
    d=run0(h,m,mode='raw');base=d['measured'];out=base.copy()
    bright=m.key=='C1_Bright'
    v=blur(h[0].astype('f'),s)*(-1 if bright else 1)
    rad=round(r/dx)
    u=v-blur(v,4*rad)
    u/=np.sqrt(blur(u*u,4*rad)+params[m.key]['noise']**2+1e-6)
    lab=base if bright else evidence(h,m,d)[0]
    for i,sl in enumerate(ndi.find_objects(lab),1):
        if not sl or (not bright and i<=base.max()):continue
        roi=tuple(slice(max(0,a.start-rad-1),min(a.stop+rad+1,b)) for a,b in zip(sl,u.shape))
        x=lab[roi]==i;v0=u[roi]
        dist=ndi.distance_transform_edt(~x)
        ring=(dist>0)&(dist<=rad)
        # Interquartile separation, paired against local material instead of a size threshold.
        lo,hi=np.percentile(v0[x],[50,75]);outside=np.median(v0[ring])
        if bright:
            if lo>=outside or lo>=0:out[roi][x]=0
        elif lo<0 and hi<outside:
            grown=ndi.binary_propagation(x,mask=x|(ring&(v0<(lo+outside)/2)))
            if (ndi.binary_dilation(grown)&(out[roi]>0)).any():continue
            if ndi.label(~x)[1]==ndi.label(~grown)[1]:out[roi][grown]=i
    return eligible(out,dx,r)[0]
def development(job):
    k,z=job;m=cat[k];st=stack(m,z)
    frozen=pd.read_csv(OUT/f'targeted_review/full{k}_{z}.csv').query("method=='Modular'")
    rows=[]
    for seed in [0,202000,202001]:
        l=candidate(noisy(st,m,10,seed) if seed else st,m)
        if not seed:
            ref=l
            with np.load(D/k/f'section{z}.npz') as f:old=unpack(f,'instances')*(unpack(f,'state')==1)
            png(A/f'{k}_{z}_before_after.png',np.hstack([overlay(st[len(st)//2],a) for a in [old,l]]))
            np.savez_compressed(A/f'{k}_{z}_development.npz',trial=l,baseline=old)
        rows.append(dict(key=k,z=z,seed=seed,method='trial',**metric(ref,l,m.dx)))
    pd.concat([frozen,pd.DataFrame(rows)]).to_csv(A/f'dev_{k}_{z}.csv',index=False)
    print(k,z,flush=True)
if __name__=='__main__':
    with ProcessPoolExecutor(2) as pool:list(pool.map(development,[('C3_AF555',245),('C3_AF555',359),('C1_Bright',0),('C1_DsRed',0)]))
