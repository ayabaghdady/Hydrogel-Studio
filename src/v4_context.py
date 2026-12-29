"""Nested context and full-field diagnostic experiments."""
from v4 import *
import phase1_v3 as v
def main():
    rows=[]
    for m in cat[2:]:
        p=dict(params[m.key],key=m.key)
        best=settings()
        a,loc=sample(m,1,320,19)
        for depth,w in cfg['contexts']:
            z=(19-depth)//2;x=(320-w)//2
            b=a[z:z+depth,x:x+w,x:x+w]
            for method in methods:
                for probe,kw in [('main',{}),('no_radius',dict(radius=0)),('weak',dict(log=True,localize=False,factor=1))]:
                    if probe!='main' and depth==13:continue
                    r,t=timed(b,p,method,**dict({'factor':best[method]},**kw))
                    cc,n=nd.label(r['network'])
                    side=e.frame_ids(cc,[1,2])
                    counts=np.bincount(cc.ravel())
                    rows.append(dict(key=m.key,method=method,probe=probe,depth=depth,width=w,x=loc['x']+x,y=loc['y']+x,
                        first=loc['first']+z,dz=p['dz'],dx=p['dx'],closed=nd.label(r['region'])[1],partial=nd.label(r['partial'])[1],
                        closed_um3=r['region'].sum()*p['dz']*p['dx']**2,side_networks=(side>0).sum(),
                        largest_side_pct=100*max(counts[side[side>0]],default=0)/b.size,
                        wall_pct=100*r['wall'].mean(),unresolved_pct=100*r['uncertain'].mean(),**t))
                    if probe=='main' and depth==19:
                        np.savez_compressed(D/f'{m.key}_{method}.npz',native=b if method=='Sobel' else [],**{k:r[k] for k in ['wall','labels','region','partial','uncertain','network']})
            save(rows,'volumes')
            print(m.key,depth,rss())
    rows=[]
    m=cat[-1]
    for j in [1,2]:
        z=sample(m,j)[1]['z']
        with v.czifile.CziFile(str(v.ROOT/m.source)) as c:a=v.read(c,m,z)
        print(a.shape)
        for kind in ['raw','bilateral','median']:
            b=prepare(a,p,kind)
            for method in methods:
                for y,x,w in [(0,0,0)]+[(y,x,1024) for y in [0,(m.Y-1024)//2,m.Y-1024] for x in [0,(m.X-1024)//2,m.X-1024]]:
                    u=b[y:y+w,x:x+w] if w else b
                    r,t=timed(u,p,method,factor=best[method])
                    rows.append(dict(z=z,x=x,y=y,width=u.shape[1],kind=kind,method=method,**measure(r,p['dx'])[0],**t))
                save(rows,'planes')
            print(z,kind)
if __name__=='__main__':main()
