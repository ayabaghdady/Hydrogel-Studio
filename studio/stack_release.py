"""One global threshold per acquisition. Slice CC with exact face-contact graph."""
from studio.production import *
from studio.backend import serial
def accumulate(k):
    m=cat[k];p=paths(k);s=(m.dz,m.dy,m.dx)
    halo=int(.5+4*m.dx/m.dz)
    hist=np.zeros(m.peak+1,'i8')
    for z in range(m.Z):
        f=p/f'blur{z}.npy'
        if not f.exists():
            check()
            start=max(0,z-halo)
            block=np.stack([clean_slice(k,j) for j in range(start,min(m.Z,z+halo+1))])
            rawfile(f,slab(block,s,z-start))
        hist+=np.bincount(np.load(f).ravel(),minlength=len(hist))
    bins=np.arange(len(hist));med=np.searchsorted(hist.cumsum(),hist.sum()/2)
    mad=np.searchsorted(np.bincount(abs(bins-med),weights=hist).cumsum(),hist.sum()/2)
    otsu=threshold_otsu(hist=(hist,bins))
    return min(otsu,med+4.4478*mad)
def summarize_slice(l,n,dx,dz):
    # Component second moments via row and column sums. Exposed X/Y faces.
    out=np.zeros((n,7))
    y,x=np.indices(l.shape,dtype='f')
    for j,w in enumerate((x*x,x*y,y*y)):out[:,j]=np.bincount(l.ravel(),weights=w.ravel(),minlength=n)
    for axis in (0,1):
        a,b=(l[:,1:],l[:,:-1]) if axis else (l[1:],l[:-1])
        edge=a!=b
        out[:,3+axis]=np.bincount(np.r_[a[edge],b[edge]],minlength=n)
    out[:,5]=np.bincount(np.r_[l[0],l[-1],l[:,0],l[:,-1]],minlength=n)
    # Local transverse chord through the largest horizontal run (not sphere thickness).
    v=np.diff(np.pad((l>0).astype('b'),((0,0),(1,1))),axis=1)
    yy,xx=np.where(v==1);end=np.where(v==-1)[1]
    np.maximum.at(out[:,6],l[yy,xx],(end-xx)*dx)
    return out[1:]
def parts(k,t):
    p=paths(k);m=cat[k];last=None
    for z in range(m.Z):
        file=p/f'part{z}.npz'
        if file.exists():continue
        check()
        n,l,st,c=local_cc(np.load(p/f'blur{z}.npy')<=t)
        if z:
            if last is None:last=np.load(p/f'local{z-1}.npy')
            x,y=links(last,l)
            meet=(last>0)&(l>0)
            back=np.bincount(l[meet],minlength=n)[1:]
            front=np.bincount(last[meet],minlength=int(last.max())+1)[1:]
        else:x=y=front=np.array([],int);back=np.zeros(n-1)
        rawfile(p/f'local{z}.npy',l)
        save(file,stats=st[1:],center=c[1:],x=x,y=y,front=front,back=back,mom=summarize_slice(l,n,m.dx,m.dz))
        last=l
        if z%50==0:print(k,'local',z,flush=True)
def finalize(k,t,verify=True):
    p=paths(k);m=cat[k];dx=m.dx;dz=m.dz;ns=[];edges=[]
    for z in range(m.Z):
        with np.load(p/f'part{z}.npz') as f:
            ns.append(len(f['stats']))
            if z:edges.append((f['x'],f['y']))
    off,g=graph(ns,edges)
    n=int(g.max())+1
    R=np.zeros((n,17));bounds=np.full((n,6),np.inf)
    for z in range(m.Z):
        ids=g[off[z]+1:off[z+1]+1]
        with np.load(p/f'part{z}.npz') as f:
            x,y,w,h,num=f['stats'].astype('f8').T;cx,cy=f['center'].T
            xx,xy,yy,sx,sy,rim,chord=f['mom'].T
            touch=(rim>0)|(z==0)|(z==m.Z-1)
            surface=(sx+sy+rim)*dx*dz+(2*num-2*f['back'])*dx**2
            br=np.zeros(len(ids))
            for a in ([edges[z-1][1]] if z else [])+([edges[z][0]] if z<m.Z-1 else []):
                br+=np.bincount(a,minlength=len(ids)+1)[1:]>1
            np.add.at(R,ids,np.column_stack([num,num*cx,num*cy,num*z,xx,xy,yy,num*cx*z,num*cy*z,num*z*z,surface,touch,br,rim,np.ones(len(ids)),np.zeros(len(ids)),f['back']]))
            np.maximum.at(R[:,15],ids,chord)
            np.minimum.at(bounds,ids,np.column_stack([x,y,np.full(len(x),z),-x-w,-y-h,np.full(len(x),-z-1)]))
    R=R[1:];bounds=bounds[1:];N=R[:,0]
    sp=np.array([dx,dx,dz]);mu=R[:,1:4]/N[:,None]
    cov=R[:,[4,5,7,5,6,8,7,8,9]].reshape(-1,3,3)/N[:,None,None]-mu[:,:,None]*mu[:,None,:]+np.eye(3)/12
    eig,U=np.linalg.eigh(cov*sp[:,None]*sp[None,:])
    ext=-bounds[:,3:]-bounds[:,:3]
    face=R[:,11]>0;branch=R[:,12]>0
    state=np.select([face,ext.min(1)<2,branch],[3,2,4],1)
    vol=N*dx*dx*dz
    tab=pd.DataFrame(dict(id=np.arange(1,n),state=state,voxels=N.astype(int),volume_um3=vol,surface_um2=R[:,10],equiv_um=np.cbrt(6*vol/np.pi),x_um=mu[:,0]*dx,y_um=mu[:,1]*dx,z_um=mu[:,2]*dz,ux=U[:,0,-1],uy=U[:,1,-1],uz=U[:,2,-1],anisotropy=np.sqrt(eig[:,-1]/eig[:,0]),max_x_chord_um=R[:,15],branch_sections=R[:,12],axial_contacts=R[:,16],sections=R[:,14]))
    assert np.isfinite(tab.anisotropy).all() and (tab.anisotropy>=1).all()
    tab.to_csv(p/'components.csv',index=False)
    lut=np.r_[0,state].astype('B')
    if not verify:
        q=np.load(p/'graph.npz');assert np.array_equal(q['g'],g) and np.array_equal(q['state'],lut)
        return
    save(p/'graph.npz',off=off,g=g,state=lut)
    for z in range(m.Z):
        check()
        l=np.load(p/f'local{z}.npy')
        ids=g[off[z]:off[z+1]+1].copy();ids[0]=0
        assert np.array_equal(ids[l]>0,np.load(p/f'blur{z}.npy')<=t)
    total=m.X*m.Y*m.Z
    return dict(key=k,voxels=total,threshold=float(t),components=n-1,enclosed=int((state==1).sum()),branch_networks=int((state==4).sum()),unresolved=int((state==2).sum()),truncated=int(face.sum()),candidate_fraction=N.sum()/total,enclosed_fraction=N[~face].sum()/total,open_fraction=N[face].sum()/total,eligible_volume_um3=vol[state==1].sum(),status='provisional')
if __name__=='__main__':
    for k,m in cat.items():
        if m.Z==1:continue
        done=paths(k)/'stack.json'
        if done.exists():continue
        start=time.monotonic();t=accumulate(k);print(k,'threshold',t,flush=True)
        parts(k,t);rec=finalize(k,t)
        rec.update(seconds=time.monotonic()-start,peak_MiB=psutil.Process().memory_info().peak_wset/2**20)
        print(rec,flush=True);done.write_text(json.dumps(serial(rec)))
