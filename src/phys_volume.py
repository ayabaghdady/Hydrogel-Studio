"""Streaming separable XYZ Gaussian, slice-normalized cutoff, exact six-face connectivity."""
from phys_full import *
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
V=R/'provisional3D'
V.mkdir(exist_ok=True)
def slices(m):
    sig=2*params[m.key]['sigma']
    radius=max(1,int(np.ceil(4*sig/m.dz)))
    cache={}
    for z in range(m.Z):
        ids=np.arange(max(0,z-radius),min(m.Z,z+radius+1))
        weights=np.exp(-.5*((ids-z)*m.dz/sig)**2)
        cache={k:a for k,a in cache.items() if k>=ids[0]}
        v0=np.zeros((m.Y,m.X),'f')
        for h,w in zip(ids,weights/weights.sum()):
            h=int(h)
            if h not in cache:cache[h]=blur(v.read_one(m,h).astype('f'),sig/m.dx)
            v0+=float(w)*cache[h]
        threshold=cut(v0,1.)
        yield z,threshold,v0<=threshold
def run3(m):
    folder=V/m.key;folder.mkdir(exist_ok=True)
    if (folder/'complete.json').exists():return
    nodes=[];edges=[];rows=[];offset=0;prev=None
    for z,th,mask in slices(m):
        n,l,stats,_=cv2.connectedComponentsWithStats(mask.view('uint8'),connectivity=4)
        border=np.zeros(n,'B');border[core.frame_ids(l,[0,1])]=1
        table=np.column_stack([stats[1:,4],border[1:],np.full(n-1,z)])
        nodes.append(table)
        if prev is not None:
            # One graph edge per pair of overlapping XY components.
            use=(l>0)&(prev>0)
            code=np.unique(prev[use].astype('int64')*n+l[use])
            edges.append(np.column_stack([code//n+old_offset-1,code%n+offset-1]))
        old_offset=offset;offset+=n-1;prev=l
        path=folder/f'z{z:04d}.npz'
        rows.append([z,th,n-1,int(mask.sum()),old_offset])
        tmp=path.with_suffix('.tmp')
        with tmp.open('wb') as f:np.savez_compressed(f,local_labels=l.astype('uint16' if n<=65536 else 'uint32'))
        tmp.replace(path)
        if z%40==0:print(m.key,z,n,offset,flush=True)
    E=np.concatenate(edges);node=np.concatenate(nodes)
    graph=coo_matrix((np.ones(len(E),'B'),(E[:,0],E[:,1])),shape=(offset,offset))
    count,comp=connected_components(graph,directed=False)
    sizes=np.bincount(comp,weights=node[:,0]).astype('int64')
    lat=np.bincount(comp,weights=node[:,1])>0
    start=np.full(count,m.Z);end=np.zeros(count,int)
    np.minimum.at(start,comp,node[:,2]);np.maximum.at(end,comp,node[:,2])
    axial=(start==0)|(end==m.Z-1);status=np.where(lat,'lateral_open',np.where(axial,'axial_partial','enclosed_candidate'))
    assert sizes.sum()==sum(r[3] for r in rows)
    tab=pd.DataFrame(dict(volume_id=np.arange(count)+1,voxels=sizes,volume_um3=sizes*(m.dx*m.dy*m.dz),first_z=start,last_z=end,lateral_contact=lat,axial_contact=axial,status=status))
    tab.to_csv(folder/'components.csv.gz',index=False)
    pd.DataFrame(rows,columns=['z','threshold','components','network_voxels','offset']).to_csv(folder/'slices.csv',index=False)
    np.save(folder/'global_ids.npy',np.r_[0,comp+1])
    rec=dict(key=m.key,planes=m.Z,shape=[m.Z,m.Y,m.X],spacing=[m.dz,m.dy,m.dx],network_voxels=int(sizes.sum()),network_fraction=float(sizes.sum()/(m.X*m.Y*m.Z)),components=count,closed=int((~(lat|axial)).sum()),lateral=int(lat.sum()),partial_only_z=int((axial&~lat).sum()),largest_voxels=int(sizes.max(initial=0)),multi_plane_closed=int(((end>start)&~(lat|axial)).sum()),status='provisional')
    (folder/'complete.json').write_text(json.dumps(rec))
    print(rec,flush=True)
def volume_slice(key,z):
    folder=V/key
    local=np.load(folder/f'z{z:04d}.npz')['local_labels'].astype('int64')
    off=int(pd.read_csv(folder/'slices.csv').iloc[z].offset)
    lut=np.load(folder/'global_ids.npy',mmap_mode='r')
    local[local>0]+=off
    return lut[local]
if __name__=='__main__':
    freeze()
    with ThreadPoolExecutor(2) as pool:list(pool.map(run3,[m for m in cat.values() if m.Z>1]))

