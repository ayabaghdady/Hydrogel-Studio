"""One prespecified acquisition gap used for stress tests, not truth."""
from studio.bt_volume import *
def run():
    k='C3_AF555';m=cat[k];z=Z[4];st=stack(m,z,2)
    sp=np.array([m.dz,m.dy,m.dx])
    r=sampling(m)[2]
    gap=(archived(z-1)>0)&(archived(z+1)>0)&(archived(z)==0)
    refs={};rows=[]
    for rate in [0,1,5,10,20,30,50]:
        for rep in range(2 if rate else 1):
            seed=3814000+100*rep+rate
            a=st.copy()
            a[1:4]=noisy(st[1:4],m,rate,seed);a[[0,4]]=noisy(st[[0,4]],m,rate,seed+10000)
            for mode in ('auto','raw'):
                h=filtered(a,m,mode)
                v=ndi.gaussian_filter(h.astype('f'),sigma=r/sp,mode='reflect')
                med=np.median(v);mad=1.4826*np.median(abs(v-med))
                for n in [2,3]:
                    t=med+n*mad
                    l,num=ndi.label(v<=t,structure=ndi.generate_binary_structure(3,1))
                    closed=np.ones(num+1,bool);closed[0]=False
                    for edge in [l[:,0],l[:,-1],l[:,:,0],l[:,:,-1]]:closed[edge]=False
                    for plane in l[[1,3]]:closed&=np.bincount(plane.ravel(),minlength=num+1)>0
                    q=closed[l]
                    if not rate:refs[mode,n]=q.copy()
                    u=refs[mode,n]
                    best=np.bincount(l[2][gap],minlength=num+1)*closed
                    area=np.bincount(l[2].ravel(),minlength=num+1)
                    rows.append(dict(rate=rate,seed=seed,mode=mode,n=n,cut=t,count=closed.sum(),input_db=db(st,a,m),db=db(st,h,m),gap_iou=np.max(best/(gap.sum()+area-best)),voxel_iou=(q&u).sum()/max(1,(q|u).sum()),volume_um3=q.sum()*sp.prod()))
                    del l,q
            print(rate,rep,flush=True)
            pd.DataFrame(rows).to_csv(B/'slab_noise.csv',index=False)
if __name__=='__main__':run()
