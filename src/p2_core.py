"""Calibrated n-dimensional pilot. No image-derived array is ground truth."""
import json
from pathlib import Path
import cv2
import numpy as np
from scipy import ndimage as nd
from skimage.segmentation import watershed
from skimage.filters import threshold_otsu

root=Path(__file__).resolve().parents[1]
cfg=json.loads((root/'configs/phase2_v3.json').read_text(encoding='utf-8-sig'))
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
        return cv2.distanceTransform(mask.astype('uint8'),cv2.DIST_L2,5)*sp[-1]
    return nd.distance_transform_edt(mask,sampling=sp).astype('f')

def gradient(a,sp):
    # Physical derivatives. NMS advances to the first voxel face along the gradient.
    der=[nd.sobel(a,axis=j)/(2*4**(a.ndim-1)*s) for j,s in enumerate(sp)]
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

def bodies(region,dist,sp,sigma,split):
    """Keep connected network separate. Merge shallow watershed divisions by saddle depth."""
    cc,n=nd.label(region)
    if not split or not n:return cc,0
    tops=(dist==nd.maximum_filter(dist,footprint=footprint(sp,max(2*sigma,sp[-1])))) & region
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
        if heights[a]-saddle[j]<cfg['prominence_sigma']*sigma:parent[a]=b
    lut=np.unique([find(i) for i in range(count+1)],return_inverse=True)[1]
    return lut[lab].astype('i'),count

def detect(a,sp,sigma,method,reverse=False,ratio=None,gap=None):
    """sp in array order. reverse tests low rather than high material contrast."""
    assert method in methods and a.ndim==len(sp) and sp[-1]==sp[-2]
    sp=tuple(float(s) for s in sp)
    d=a.ndim
    con=nd.generate_binary_structure(d,1)
    # Denoising scale is shared. Use robust additive tile correction on a common XY grid.
    h,w=a.shape[-2:]
    t=a.reshape((-1,h,w)).astype('f')
    if reverse:t=-t
    nh,nw=min(4,h//32),min(4,w//32)
    assert h%nh==w%nw==0
    floor=np.percentile(t.reshape(len(t),nh,h//nh,nw,w//nw),10,axis=(0,2,4))
    field=cv2.resize(floor.astype('f'),(w,h))
    f=nd.gaussian_filter((t-field).reshape(a.shape),[sigma/s for s in sp])
    # Suppress isolated hot voxels in threshold estimation only.
    f=np.clip(f,0,np.percentile(f,99.95))
    constant=np.ptp(f)==0
    cut=float(threshold_otsu(f,nbins=1024)) if not constant else 0.
    strong=f>cut
    low=f>cut*cfg['lower_otsu']
    gcut=0.
    if method in ('Sobel','Canny'):
        g,peak=gradient(f,sp)
        gcut=float(threshold_otsu(g,nbins=1024)) if g.max()>0 else 0.
        high=peak & (g>gcut)
        if method=='Canny':
            weak=peak & (g>gcut*(cfg['low_ratio'] if ratio is None else ratio))
            edge=follow(weak,high,nd.generate_binary_structure(d,d))
        else:edge=high
        vicinity=nd.maximum_filter(edge,footprint=footprint(sp,max(2*sigma,sp[-1])))
        # Require gradient support for every reconstructed ridge component.
        wall=follow(low,low&vicinity,con) & (strong|vicinity)
        wall|=edge & low
    elif method=='Watershed':
        wall=follow(low,strong,con)
        edge=surface(wall)
    else:
        wall=strong
        edge=surface(wall)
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
        valid=nd.maximum(dist,cc,np.arange(n+1))>=cfg['min_radius_sigma']*sigma
        candidate &= valid[cc]
        dist[~candidate]=0
    enclosed=candidate & ~outside[cc]
    partial=candidate & outside[cc]
    labels,nseed=bodies(candidate,dist,sp,sigma,method=='Watershed')
    assert np.array_equal(labels>0,candidate)
    uncertain=(closed^wall)|(low^strong)|(net&~enclosed)
    return dict(edge=edge,wall=closed,added=closed^wall,network=net,accessible=net&outside[cc],
                region=enclosed,partial=partial,labels=labels,uncertain=uncertain,
                boundary=surface(enclosed),cut=cut,gcut=gcut,seeds=nseed,
                components=n)

def scores(a,b):
    na,nb=int(a.sum()),int(b.sum())
    tp=int((a&b).sum())
    return dict(precision=tp/na if na else np.nan,recall=tp/nb if nb else np.nan,
        dice=2*tp/(na+nb) if na+nb else np.nan,iou=tp/(na+nb-tp) if na+nb else np.nan)

def validate(result,truth,sp):
    """Only for known phantoms. Exact overlap, physical surface distance and instance matching."""
    mask=truth>0
    reg=result['region']
    pred=result['labels']*reg
    a,b=result['boundary'],surface(mask)
    out=scores(reg,mask)
    tol=cfg['tolerance_um']
    if a.any() and b.any():
        ab=nd.distance_transform_edt(~b,sampling=sp)[a]
        ba=nd.distance_transform_edt(~a,sampling=sp)[b]
        p,r=(ab<=tol).mean(),(ba<=tol).mean()
        hd=max(np.percentile(ab,95),np.percentile(ba,95))
    else:p=r=0.;hd=np.nan
    # At strict IoU > .5 each pair is unique for disjoint label sets.
    n=int(truth.max()); k=int(pred.max())
    mat=np.bincount((truth.astype('int64')*(k+1)+pred).ravel(),minlength=(n+1)*(k+1)).reshape(n+1,k+1)
    inter=mat[1:,1:]
    union=mat.sum(1)[1:,None]+mat.sum(0)[None,1:]-inter
    iou=inter/np.maximum(union,1)
    good=iou>cfg['match_iou']
    nt=(mat.sum(1)[1:]>0).sum(); npred=(mat.sum(0)[1:]>0).sum()
    den=nt+npred
    out.update(boundary_precision=p,boundary_recall=r,boundary_f1=2*p*r/(p+r) if p+r else 0,
        hd95_um=hd,instances=npred,true_instances=nt,matched=good.sum(),
        instance_f1=2*good.sum()/den if den else np.nan,pq=2*iou[good].sum()/den if den else np.nan,
        splits=((inter>0).sum(1)>1).sum(),merges=((inter>0).sum(0)>1).sum(),
        size_bias_pct=100*(reg.sum()/mask.sum()-1) if mask.any() else np.nan)
    return out

