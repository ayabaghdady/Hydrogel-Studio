"""V4 calibrated segmentation. No contour repair by default. No image-derived array is ground truth."""
import json
from pathlib import Path
import cv2
import numpy as np
from scipy import ndimage as nd
from skimage.segmentation import watershed
def threshold_otsu(a,nbins=1024):
    """Return the largest representable value below the next histogram bin.
    Native masks use strict >. A bin midpoint can split the winning lower class.
    """
    if np.ptp(a)==0:return float(a.flat[0])
    h,edges=np.histogram(a,bins=nbins)
    centers=(edges[:-1].astype(float)+edges[1:])/2
    n=h.cumsum()[:-1].astype(float)
    total=(h*centers).sum()
    moment=np.cumsum(h*centers)[:-1]
    between=(total*n-a.size*moment)**2/np.maximum(n*(a.size-n),1)
    right=edges[int(np.argmax(between))+1]
    return float(np.nextafter(right,np.array(-np.inf,dtype=edges.dtype)))

root=Path(__file__).resolve().parents[1]
cfg=json.loads((root/'configs/phase2_v4.json').read_text(encoding='utf-8-sig'))
methods=['Sobel','Canny','Otsu','Watershed']

def footprint(sp,r):
    n=np.floor(r/np.asarray(sp)).astype(int)
    return sum((x*s)**2 for x,s in zip(np.ogrid[tuple(slice(-i,i+1) for i in n)],sp)) <= r*r+1e-10

def surface(region):
    return region & ~nd.binary_erosion(region,border_value=1)

def follow(low,high,conn):
    cc,n=nd.label(low,conn)
    hits=np.bincount(cc[high],minlength=n+1)>0
    hits[0]=False
    return hits[cc]

def distance(mask,sp):
    if mask.ndim==2:
        return cv2.distanceTransform(mask.astype('uint8'),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)*sp[-1]
    return nd.distance_transform_edt(mask,sampling=sp).astype('f')

TRANSVERSE_PHYSICAL=True

def gradient(a,sp):
    # Physical derivatives. NMS advances to the first voxel face along the gradient.
    if a.ndim==3 and not TRANSVERSE_PHYSICAL:
        der=[nd.sobel(a,axis=j)/(32*s) for j,s in enumerate(sp)]
    elif a.ndim==2:
        der=[nd.sobel(a,axis=j)/(8*s) for j,s in enumerate(sp)]
    else:
        # Generalized Sobel. Match transverse smoothing variance dx²/2
        # on each physical axis instead of applying [1,2,1] across coarse Z.
        der=[]
        for j,s in enumerate(sp):
            g0=nd.correlate1d(a,[-.5,0,.5],axis=j)/s
            for k,step in enumerate(sp):
                if k==j:continue
                q=.25*(min(sp)/step)**2
                g0=nd.correlate1d(g0,[q,1-2*q,q],axis=k)
            der.append(g0)
    g=np.sqrt(sum(t*t for t in der))
    step=[t/s for t,s in zip(der,sp)]
    scale=np.maximum(np.maximum.reduce([abs(t) for t in step]),1e-12)
    coords=np.indices(a.shape,dtype='f')
    delta=np.asarray(step,dtype='f')/scale
    keep=(g>nd.map_coordinates(g,coords+delta,order=1,mode='nearest'))
    keep &= g>=nd.map_coordinates(g,coords-delta,order=1,mode='nearest')
    return g,keep

def frame_ids(cc,axes):
    return np.unique(np.concatenate([np.take(cc,i,axis=j).ravel() for j in axes for i in (0,-1)]))

def bodies(region,dist,sp,sigma,split,neck=1,marker=2):
    """Keep connected network separate. Merge shallow watershed divisions by saddle depth."""
    cc,n=nd.label(region)
    if not split or not n:return cc,0
    tops=(dist==nd.maximum_filter(dist,footprint=footprint(sp,max(marker*sigma,sp[-1])))) & region
    markers,count=nd.label(tops)
    missing=np.setdiff1d(np.arange(1,n+1),np.unique(cc[tops]))
    if len(missing):
        for pos in nd.maximum_position(dist,cc,missing):
            count+=1
            markers[pos]=count
    lab=watershed(-dist,markers,mask=region,connectivity=1)
    heights=nd.maximum(dist,lab,np.arange(count+1))
    pairs=[]; passes=[]
    for j in range(lab.ndim):
        p,q=np.moveaxis(lab,j,0),np.moveaxis(dist,j,0)
        a,b=p[:-1],p[1:]
        t=(a!=b)&(a>0)&(b>0)
        pairs.append(np.column_stack([a[t],b[t]]))
        passes.append(np.minimum(q[:-1][t],q[1:][t]))
    pair=np.concatenate(pairs); saddle=np.concatenate(passes)
    parent=np.arange(count+1)
    def find(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]]
            i=parent[i]
        return i
    for j in np.argsort(-saddle):
        a,b=map(find,pair[j])
        if a==b:continue
        if heights[a]>heights[b]:a,b=b,a
        if heights[a]-saddle[j]<neck*sigma:parent[a]=b
    lut=np.unique([find(i) for i in range(count+1)],return_inverse=True)[1]
    return lut[lab].astype('i'),count

def detect(a,sp,sigma,method,reverse=False,ratio=None,gap=0,factor=1.,grad_factor=1.,grid=4,ratio_floor=None,radius=None,axial=True,neck=1,marker=2,localize=True):
    """sp in array order. reverse tests low rather than high material contrast."""
    if method not in methods or a.ndim!=len(sp) or sp[-1]!=sp[-2] or min(sp)<=0 or not np.isfinite(a).all() or sigma<=0:raise ValueError('Invalid data, method or spacing')
    sp=tuple(float(s) for s in sp)
    d=a.ndim
    con=nd.generate_binary_structure(d,1)
    # Denoising scale is shared. Use robust additive tile correction on a common XY grid.
    h,w=a.shape[-2:]
    t=a.reshape((-1,h,w)).astype('f')
    if reverse:t=-t
    nh,nw=max(1,min(grid,h//32)),max(1,min(grid,w//32))
    if h%nh or w%nw:raise ValueError('Tile grid must divide field')
    floor=np.percentile(t.reshape(len(t),nh,h//nh,nw,w//nw),10,axis=(0,2,4))
    field=cv2.resize(floor.astype('f'),(w,h))
    f=nd.gaussian_filter((t-field).reshape(a.shape),[sigma/s for s in sp])
    # Winsorization affects gradients too. Preserve sparse nonconstant inputs.
    f=np.maximum(f,0)
    cap=np.percentile(f,99.95)
    if cap>0:f=np.minimum(f,cap)
    constant=np.ptp(f)==0
    cut=float(threshold_otsu(f,nbins=1024)) if not constant else 0.
    cut*=factor
    strong=f>cut
    low=f>cut*(cfg['lower_otsu'] if ratio_floor is None else ratio_floor)
    gcut=0.
    if method in ('Sobel','Canny'):
        g,peak=gradient(f,sp)
        gcut=float(threshold_otsu(g,nbins=1024)) if g.max()>0 else 0.
        gcut*=grad_factor
        high=peak & (g>gcut)
        if method=='Canny':
            weak=peak & (g>gcut*(cfg['low_ratio'] if ratio is None else ratio))
            links=nd.generate_binary_structure(d,d)
            if d==3 and axial:
                links[[0,2]]=False
                links[[0,2],1,1]=True
            edge=follow(weak,high,links)
        else:edge=high
        vicinity=nd.maximum_filter(edge,footprint=footprint(sp,max(2*sigma,sp[-1])))
        # Require gradient support for every reconstructed ridge component.
        wall=follow(low,low&vicinity,con) & (strong|vicinity)
        wall|=edge & low
        wall=follow(wall,wall&vicinity,con)
    elif method=='Watershed':
        wall=follow(low,strong,con)
        edge=surface(wall)
    else:
        wall=strong
        edge=surface(wall)
    # Optional inner interface estimate. Retain the ridge support constraint
    # but exclude subthreshold fluorescent tails from the wall.
    if localize:
        wall &= strong
        if method=='Watershed':edge=surface(wall)
    rad=sigma*(cfg['gap_sigma'] if gap is None else gap)
    st=footprint(sp,rad)
    # Extensive closing with clipped frame, retain inferred additions as uncertainty.
    closed=nd.binary_erosion(nd.binary_dilation(wall,st),st,border_value=1) | wall
    net=~closed
    cc,n=nd.label(net,con)
    sides=frame_ids(cc,range(d-2,d))
    border=frame_ids(cc,range(d))
    lateral=np.zeros(n+1,bool); lateral[sides]=True
    outside=np.zeros(n+1,bool);outside[border]=True
    candidate=net & ~lateral[cc]
    dist=np.zeros_like(f)
    if candidate.any():
        dist=distance(candidate,sp)
        valid=nd.maximum(dist,cc,np.arange(n+1))>=(cfg['min_radius_sigma']*sigma if radius is None else radius)
        candidate &= valid[cc]
        dist[~candidate]=0
    enclosed=candidate & ~outside[cc]
    partial=candidate & outside[cc]
    labels,nseed=bodies(candidate,dist,sp,sigma,method=='Watershed',neck,marker)
    assert np.array_equal(labels>0,candidate)
    uncertain=(closed^wall)|(low^strong)|(net&~enclosed)
    return dict(edge=edge,wall=closed,added=closed^wall,network=net,accessible=net&outside[cc],
                region=enclosed,partial=partial,labels=labels,uncertain=uncertain,
                boundary=surface(enclosed),cut=cut,gcut=gcut,seeds=nseed,
                components=n)
