"""Calibrated slab filtering, seam unions and per-parent volumetric watershed."""
import numpy as np
from scipy import ndimage as nd
from skimage.filters import threshold_otsu
from skimage.morphology import h_maxima
from skimage.segmentation import watershed
from studio.volume import measure
def stitch(mask,step):
    labels=np.zeros(mask.shape,'i');p=[0];joins=0
    def root(i):
        while p[i]!=i:p[i]=p[p[i]];i=p[i]
        return i
    for start in range(0,len(mask),step):
        g=labels[start:start+step]
        cc,n=nd.label(mask[start:start+step]);offset=len(p)-1
        g[:]=np.where(cc,cc+offset,0);p.extend(range(offset+1,offset+n+1))
        if start:
            a,b=labels[start-1],g[0];hit=(a>0)&(b>0)
            for x,y in np.unique(np.column_stack((a[hit],b[hit])),axis=0):
                i,j=root(x),root(y)
                if i!=j:p[max(i,j)]=min(i,j);joins+=1
    lut=np.array([root(i) for i in range(len(p))])
    return np.unique(lut,return_inverse=True)[1].astype('i')[labels],joins
def analyze(a,spacing,peak,step=8,mode='shield',origin=None,shape=None):
    s=np.array(spacing);sigma=max(s[1:])/s
    if a.size>16000000:raise MemoryError('Global connectivity workspace limited to 16M voxels')
    # Native physical neighborhood within one lateral diagonal, expanded axially only when sampled.
    zz,yy,xx=np.mgrid[-1:2,-1:2,-1:2]
    foot=((zz*s[0])**2+(yy*s[1])**2+(xx*s[2])**2)<=2.001*max(s[1:])**2
    v=np.empty_like(a,'f');proc=np.empty_like(v)
    halo=2+int(4*sigma[0]+.5)
    for start in range(0,len(a),step):
        lo=max(0,start-halo);stop=min(len(a),start+step)
        b=a[lo:stop+halo].astype('f')
        if mode!='none':
            med=nd.median_filter(b,footprint=foot)
            if mode=='median':b=med
            else:
                rail=(b==peak)|(b==0)
                # Retain coherent plateaus. Replace inconsistent extreme samples only.
                valid=np.where(rail,np.nan,b)
                near=nd.maximum_filter(np.nan_to_num(valid),footprint=foot)
                change=rail&(med!=b)&((b==0)|(near<peak*.5))
                b[change]=med[change]
        sl=slice(start-lo,stop-lo)
        proc[start:stop]=b[sl];v[start:stop]=nd.gaussian_filter(b,sigma)[sl]
    center=np.median(v);t=min(center+4.4478*np.median(abs(v-center)),threshold_otsu(v))
    void=(v<=t)&(v.max()>v.min())
    cc,joins=stitch(void,step)
    touch=np.zeros(cc.max()+1,'B')
    for axis in range(3):
        for end in (0,-1):
            acquired=origin is not None and (origin[axis]==0 if end==0 else origin[axis]+a.shape[axis]==shape[axis])
            touch[np.unique(cc.take(end,axis))]|=2 if acquired else 1
    touch[0]=0
    flags=touch[cc];op=flags>0
    labels=np.zeros_like(cc);markers=np.zeros_like(cc);counter=0;seeds=0
    for i,box in enumerate(nd.find_objects(cc),1):
        if not box or touch[i] or any(j.stop-j.start==1 for j in box):continue
        tile=tuple(slice(k.start-1,k.stop+1) for k in box)
        mask=cc[tile]==i
        dist=nd.distance_transform_edt(mask,sampling=s)
        mk,n=nd.label(h_maxima(dist,max(s[1:]),footprint=nd.generate_binary_structure(3,1)))
        markers[tile][mk>0]=mk[mk>0]+seeds;seeds+=n
        grad=np.sqrt(sum(g*g for g in np.gradient(v[tile],*s)))
        body=watershed(-dist+max(s[1:])*grad/max(1.,grad.max()),mk,mask=mask)
        valid=np.zeros(n+1,bool)
        for j,bounds in enumerate(nd.find_objects(body),1):
            if bounds and all(q.stop-q.start>1 for q in bounds):valid[j]=True
        hits=valid[body];labels[tile][hits]=np.cumsum(valid)[body[hits]]+counter
        counter+=int(valid.sum())
    table=measure(labels,s)
    enclosed=void&~op
    return dict(labels=labels,open=op,processed=proc,material=~void,unresolved=enclosed&(labels==0),markers=markers,table=table,flags=flags,networks=cc*op,
        summary=dict(count=counter,total_void_um3=void.sum()*np.prod(s),porosity=void.mean(),open_fraction=op.mean(),enclosed_fraction=enclosed.mean(),threshold=t,seam_unions=joins,parents=cc.max(),marker_count=seeds,open_networks=np.count_nonzero(touch)))
