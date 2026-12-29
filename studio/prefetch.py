"""Equivalent separable halo filtering for the third stack."""
from studio.stack_release import *
if __name__=='__main__':
    k='C3_AF555';m=cat[k];s=m.dz,m.dy,m.dx;h=int(.5+4*m.dx/m.dz)
    for z in range(m.Z):
        f=paths(k)/f'blur{z}.npy'
        if f.exists():continue
        check()
        lo=max(0,z-h)
        a=np.stack([clean_slice(k,j) for j in range(lo,min(m.Z,z+h+1))])
        b=nd.gaussian_filter1d(a,m.dx/m.dz,axis=0,output=np.float32)[z-lo]
        y=np.rint(nd.gaussian_filter(b,1.)).astype('uint16')
        if z in (0,2,381):assert np.array_equal(y,slab(a,s,z-lo))
        rawfile(f,y)
        if z%60==0:print(z,flush=True)
