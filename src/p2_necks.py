"""Audit watershed contacts. Keep base labels; provide a conservative alternative."""
from p2_stress import *
from skimage.color import label2rgb
from p2_figures import plt,show

def coarsen(ids,sp,sig,fraction=.5):
    dist=distance(ids>0,sp)
    n=int(ids.max())
    if not n:return ids
    heights=nd.maximum(dist,ids,np.arange(n+1))
    edges={}
    for axis in range(ids.ndim):
        L=np.moveaxis(ids,axis,0)
        H=np.moveaxis(dist,axis,0)
        u,vv=L[:-1],L[1:]
        t=(u!=vv)&(u>0)&(vv>0)
        for i,j,z in zip(u[t],vv[t],np.minimum(H[:-1][t],H[1:][t])):
            k=tuple(sorted((int(i),int(j))))
            edges[k]=max(z,edges.get(k,0))
    parent=np.arange(n+1)
    def find(i):
        while parent[i]!=i:i=parent[i]
        return i
    for (i,j),h in sorted(edges.items(),key=lambda t:-t[1]):
        i,j=find(i),find(j)
        if i==j:continue
        if heights[i]>heights[j]:i,j=j,i
        # A division must have both a substantial valley and a resolvable minor lobe.
        if h>=fraction*heights[i] or heights[i]<6*sig:parent[i]=j
    lut=np.unique([find(i) for i in range(n+1)],return_inverse=True)[1]
    result=lut[ids]
    assert np.array_equal(result>0,ids>0)
    return result

def review_splits(d):
    method='Watershed'
    e=extra_dir(method,d)
    dest=e/'neck_review.csv'
    if dest.exists():return pd.read_csv(dest)
    rows=[]
    f,ax=plt.subplots(3,3,figsize=(11,11),layout='constrained')
    for m in catalog().itertuples():
        sig=profile(m)[0]
        sp=(m.dy,m.dx)
        cases=[('crop',bundle(method,d)/'2D'/m.key/'review.npz',sp)]
        if m.key=='C3_AF555':cases.append(('full',e/'context.npz',sp))
        if m.key=='C2bis_AF555':cases.append(('partial',e/'wide'/(m.key+'.npz'),(m.dz,*sp)))
        for tag,p,s in cases:
            ids=np.load(p)['labels']
            merged=coarsen(ids,s,sig)
            cc,n=nd.label(ids>0)
            rows.append(dict(key=m.key,view=tag,connected=n,original=ids.max(),conservative=merged.max()))
            compressed(e/(m.key+'_'+tag+'_neck.npz'),labels=merged.astype('uint32'))
            if tag!='crop' or m.key=='C2_AF555':
                i={'C2_AF555':0,'C2bis_AF555':1,'C3_AF555':2}[m.key]
                for b,img in zip(ax[i],[cc,ids,merged]):
                    b.imshow(label2rgb(img if img.ndim==2 else img[4],bg_label=0))
                    b.set_xticks([]);b.set_yticks([])
                ax[i,0].set_ylabel(m.key+' '+tag)
    for b,title in zip(ax[0],['Connected support','Initial divisions','Neck check']):b.set_title(title)
    f.suptitle('Watershed sensitivity • middle slab is truncated in Z')
    show(f,e/'neck_review.png')
    out=[]
    sig=profile(next(t for t in catalog().itertuples() if t.key=='C2_AF555'))[0]
    for dim in [2,3]:
        for shape in shapes:
            _,truth,sp=phantom(shape,'base',dim==3)
            ids=np.load(d/'trials'/f'{dim}D_{shape}.npz')['labels']
            lab=coarsen(ids,sp,sig)
            out.append(dict(dim=dim,shape=shape,**validate(dict(labels=lab,region=lab>0,boundary=surface(lab>0)),truth,sp)))
    write(pd.DataFrame(out),e/'neck_synthetic.csv')
    write(pd.DataFrame(rows),dest)
    return pd.DataFrame(rows)
if __name__=='__main__':print(review_splits(begin('Watershed')))

