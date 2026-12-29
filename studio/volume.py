"""AF555 ROI analysis. Array axes and physical spacing are ZYX."""
import numpy as np
import pandas as pd
from scipy import ndimage as nd
from skimage.filters import threshold_otsu
from skimage.segmentation import watershed
from skimage.morphology import h_maxima

def surface(b,s):
    return sum(np.count_nonzero(np.diff(np.pad(b,1),axis=i))*np.prod(s)/s[i] for i in range(3))

def measure(l,s):
    rows=[]
    for i,sl in enumerate(nd.find_objects(l),1):
        if sl is None:continue
        b=l[sl]==i
        p=np.argwhere(b)*s
        c=p.mean(0)
        val,vec=np.linalg.eigh((p-c).T@(p-c)/len(p)+np.diag(s*s/12))
        z,y,x=c+s*np.array([u.start for u in sl])
        v=len(p)*np.prod(s)
        a,d,e=np.sqrt(5*val[::-1])
        uz,uy,ux=vec[:,-1]
        rows.append((i,x,y,z,v,surface(b,s),np.cbrt(6*v/np.pi),a,d,e,ux,uy,uz))
    return pd.DataFrame(rows,columns='id x_um y_um z_um volume_um3 surface_um2 diameter_um a_um b_um c_um ux uy uz'.split())

def run(stack,spacing,peak,mode='blind'):
    """Physical filtering, fluorescence threshold and volumetric watershed.
    Open paths are kept intact. A section spanning only one plane is unresolved.
    """
    s=np.array(spacing,float)
    if stack.ndim!=3 or min(stack.shape)<3 or not (np.isfinite(s)&(s>0)).all():raise ValueError('Require calibrated ZYX volume')
    if stack.size>16000000:raise MemoryError('Use a smaller native volume ROI (16 Mvox maximum)')
    a=stack.astype('f')
    sigma=max(s[1:])/s
    if mode=='blind':
        hit=(a==0)|(a==peak)
        if hit.any():
            n=nd.uniform_filter((~hit).astype('f'),3)
            avg=nd.uniform_filter(np.where(hit,0,a),3)/np.maximum(n,.001)
            adj=nd.maximum_filter(np.where(hit,0,a),3)
            sel=hit&(n>.15)&((a==0)|(adj<peak/2))
            a[sel]=avg[sel]
    elif mode=='median':
        a=nd.median_filter(a,(3 if sigma[0]>=.45 else 1,3,3))
    elif mode=='gaussian':a=nd.gaussian_filter(a,sigma)
    elif mode!='none':raise ValueError(mode)
    v=nd.gaussian_filter(a,sigma)
    med=np.median(v)
    t=min(med+4.4478*np.median(abs(v-med)),threshold_otsu(v))
    void=(v<=t)&(v.max()>v.min())
    op=nd.binary_propagation(np.zeros_like(void),mask=void,border_value=1)
    enclosed=void&~op
    dist=nd.distance_transform_edt(enclosed,sampling=s)
    mk,n=nd.label(h_maxima(dist,max(s[1:]),footprint=nd.generate_binary_structure(3,1)))
    grad=np.sqrt(sum(g*g for g in np.gradient(v,*s)))
    labels=watershed(-dist+max(s[1:])*grad/max(float(grad.max()),1.),mk,mask=enclosed)
    good=np.zeros(n+1,bool)
    for i,sl in enumerate(nd.find_objects(labels),1):
        if sl and all(j.stop-j.start>1 for j in sl):good[i]=True
    labels=np.cumsum(good,dtype=np.int32)[labels]*good[labels]
    unresolved=enclosed&(labels==0)
    tab=measure(labels,s)
    summ=dict(count=len(tab),total_void_um3=void.sum()*np.prod(s),porosity=void.mean(),open_fraction=op.mean(),
              enclosed_fraction=enclosed.mean(),unresolved_fraction=unresolved.mean(),threshold=float(t),
              open_components=nd.label(op)[1],components6=nd.label(void)[1],components26=nd.label(void,np.ones((3,3,3)))[1])
    return dict(labels=labels,open=op,processed=a,material=~void,unresolved=unresolved,markers=mk,table=tab,summary=summ)

