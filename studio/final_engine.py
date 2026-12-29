"""One bounded correction and disk-backed global six-connectivity."""
from studio.release import *
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from functools import lru_cache
from skimage.filters import threshold_otsu
cv2.setNumThreads(1)
def correction(st,m,d,learn):
    # Conservative route only for planar relative-contrast imaging.
    # Alternative lower-frequency illumination estimate with positive gradient evidence.
    a=st[len(st)//2];dx,s,r=sampling(m)
    v=blur(a.astype('f'),s)*(-1 if m.key=='C1_Bright' else 1)
    contrast=blur(v,6*s)-v
    cc,sz,op=label(contrast>threshold_otsu(contrast))
    u=np.uint8(np.clip((v-v.min())*255/max(1,np.ptp(v)),0,255))
    g=cv2.magnitude(cv2.Sobel(u,cv2.CV_32F,1,0),cv2.Sobel(u,cv2.CV_32F,0,1))
    h=threshold_otsu(g)
    edge=cv2.dilate(((cv2.Canny(u,h/2,h,L2gradient=True)>0)|(g>h)).astype('B'),np.ones((3,3),'B'))
    border=(cc>0)&(cc!=cv2.erode(cc.astype('f'),np.ones((3,3),'B')))
    def avg(v,q):
        i=cc[q]
        return np.bincount(i,weights=v[q],minlength=len(sz))/np.maximum(np.bincount(i,minlength=len(sz)),1)
    body=cc>0;clear=maxima(cc,core_distance(body,dx),len(sz))
    ok=(clear>=r)&(avg(d['instances']>0,body)==0)&(avg(edge,border)>=.5)
    if learn:
        x=features2(st,m);w=np.load(P/'weights.npy').astype('f')
        prob,rim=np.moveaxis(expit(x@w[:,:5].T+w[:,5]),-1,0)
        ok&=(avg(prob,body)>=.5)&(avg(rim,border)>=.5)
    ok[0]=False
    add=ok[cc]
    l=np.where(add,cc+d['instances'].max(),d['instances']).astype('i')
    b,t,loops=eligible(l,dx,r)
    state=d['state'].copy();state[add]=2;state[b>0]=1
    return dict(d,instances=l,measured=b,objects=t,loops=loops,state=state,region=nd.label(l>0)[0],added=add,declined=body&~add&(d['instances']==0))
def filtered_plane(a,m):
    return guard(a.copy(),m)
def smooth3(block,s):
    sigma=max(s[1:])/np.array(s)
    return nd.gaussian_filter(block.astype('f'),sigma)
def slab(block,s,i):
    v=smooth3(block,s)
    return np.rint(v[i]).astype('uint16')
def local_cc(mask):
    return cv2.connectedComponentsWithStats(mask.astype('B'),connectivity=4,ltype=cv2.CV_32S)
def links(a,b):
    hit=(a>0)&(b>0)
    # Adjacent Z contacts. Compress runs before uniquing.
    code=a.astype('int64')*(int(b.max())+1)+b
    code[~hit]=0;u=np.unique(code[code!=np.roll(code,1,axis=1)]);u=np.union1d(u,code[:,0]);u=u[u>0]
    return np.divmod(u,int(b.max())+1)
def graph(ns,edges):
    off=np.cumsum([0]+ns)
    x=np.concatenate([a+off[i] for i,(a,b) in enumerate(edges)])
    y=np.concatenate([b+off[i+1] for i,(a,b) in enumerate(edges)])
    g=coo_matrix((np.ones(len(x),'B'),(x,y)),shape=(off[-1]+1,)*2)
    return off,connected_components(g,directed=False)[1]
def test():
    a=np.random.default_rng(145).integers(0,4000,(23,128,128),dtype='uint16')
    for m in list(cat.values())[2:]:
        s=m.dz,m.dy,m.dx;h=int(.5+4*m.dx/m.dz)
        v=np.stack([slab(a[max(0,z-h):z+h+1],s,min(z,h)) for z in range(len(a))])
        assert np.array_equal(v,np.rint(smooth3(a,s)))
        b=v<1900
        ls=[local_cc(q)[1] for q in b]
        off,g=graph([int(q.max()) for q in ls],[links(x,y) for x,y in zip(ls,ls[1:])])
        y=np.stack([g[np.where(x,x+off[i],0)] for i,x in enumerate(ls)])
        truth,n=nd.label(b)
        assert np.unique(y).size==n+1==np.unique(y.astype('i8')*(n+1)+truth).size
        print(m.key,n,'equivalent')
if __name__=='__main__':test()
