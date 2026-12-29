"""Bounded lateral context test. X/Y origin is fixed across all methods."""
from p2_extra import *
def wide_input(m):
    cx,cy=cfg['centers'][m.key]
    w=640
    z=m.Z//2
    x=cx-w//2;y=cy-w//2
    with v.czifile.CziFile(str(root/m.source)) as c:
        a=np.stack([v.read(c,m,j)[y:y+w,x:x+w].copy() for j in range(z-4,z+5)])
    return a,(m.dz,m.dy,m.dx),dict(key=m.key,x=x,y=y,z=z,first=z-4,last=z+4,width=w,
        dx=m.dx,dy=m.dy,dz=m.dz,sha256=hashlib.sha256(a.tobytes()).hexdigest())

def wide(method,d):
    out=extra_dir(method,d)/'wide'
    rows=[]
    for m in catalog().itertuples():
        if m.key not in ['C2_AF555','C2bis_AF555']:continue
        p=out/(m.key+'.csv')
        if not p.exists():
            a,sp,loc=wide_input(m)
            sig,k,col,med=profile(m)
            b=pre(a,'Bilateral',m.peak,k,col,med,sig/m.dx)
            r=adjusted(b,sp,sig,col/2,method,3)
            vals=dict(method=method,**loc,**summarize(r))
            compressed(p.with_suffix('.npz'),**{n:r[n] for n in ('labels','region','partial','wall','added','accessible','uncertain')})
            write(pd.DataFrame([vals]),p)
            print(method,m.key,vals['instances'],vals['partial_instances'],vals['partial_pct'],flush=True)
            del a,r,b
        rows.append(pd.read_csv(p))
    result=pd.concat(rows,ignore_index=True)
    write(result,out/'summary.csv')
    return result
if __name__=='__main__':
    for method in methods:wide(method,begin(method))

