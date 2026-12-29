"""Hold support constant while varying only the marker and saddle tests."""
from v4_images import *
import phase1_v3 as v
def run():
    rows=[]
    m=cat[-1];p=params[m.key];s=p['sigma'];sp=(m.dx,m.dx)
    for z in [217,316]:
        with v.czifile.CziFile(str(e.root/m.source)) as c:a=v.read(c,m,z)
        r=segment(a,p,'Watershed',log=True)
        mask=r['region'];dist=e.distance(mask,sp)
        sl=nd.find_objects(mask.astype('uint8'))[0]
        u=mask[sl];d=dist[sl]
        fig,ax=plt.subplots(1,3,figsize=(14,5))
        for k,n in [(1,.5),(2,1),(3,2),(4,4),(6,2),(2,4),(4,1),(2,2)]:
            # use full domain around bounding box for marker maxima
            b,seeds=e.bodies(mask,dist,sp,s,True,n,k)
            assert np.array_equal(b>0,mask)
            rows.append(dict(z=z,marker_um=k*s,neck_um=n*s,components=nd.label(mask)[1],area_um2=mask.sum()*m.dx**2,
                seeds=seeds,ids=b.max(),area_median_um2=np.median(np.bincount(b.ravel())[1:])*m.dx**2))
            if (k,n) in [(1,.5),(2,1),(4,4)]:
                h=ax[{1:0,2:1,4:2}[k]]
                h.imshow(norm(a[sl]),cmap='gray')
                h.imshow(np.ma.masked_equal(b[sl],0),alpha=.65,cmap='turbo',interpolation='nearest')
                h.axis('off');h.set_title(f'{b.max()} IDs  •  marker {k*s:.2f} µm  •  neck {n*s:.2f} µm')
        fig.tight_layout();fig.savefig(R/f'neck_{z}.png');plt.close(fig)
        table('necks',rows)
        print(z)
if __name__=='__main__':run()
