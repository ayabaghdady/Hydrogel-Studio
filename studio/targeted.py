"""One isolated paired test. Input is a stack after the specified noise filter."""
from studio.refinement import *
from studio.production import unpack
from mod_model import split
T=OUT/'targeted_review'
T.mkdir(exist_ok=True)

def trial(st,m):
    d=run0(st,m,mode='raw')
    base=d['measured'];out=base.copy();dx,s,r=sampling(m)
    rows=[]
    if m.key=='C3_AF555' and len(st)==3 and d['pathway']=='native':
        # One robust scale below the native cut, only for open components.
        _,_,v,_,t=region(st,m,mode='raw')
        delta=1.4826*np.median(abs(v-np.median(v)))
        cc,sz,_=label(v<=t-delta)
        sides=[region(x[None],m,mode='raw')[0] for x in st[::2]]
        mid=blur(st[1].astype('f'),2*s)
        allowed=np.zeros(len(sz),bool)
        for i,sl in enumerate(ndi.find_objects(cc),1):
            if sl is None or min(sz[i],np.prod(cc[sl].shape))<(r/dx)**2:continue
            u=cc[sl]==i
            if not np.all(d['state'][sl][u]==3):continue
            scores=[]
            for l in sides:
                h=np.bincount(l[sl][u])
                if len(h)<2:scores.append(0);continue
                j=1+h[1:].argmax()
                scores.append(h[j]/(sz[i]+np.sum(l==j)-h[j]))
            rim=core.surface(np.pad(u,1))[1:-1,1:-1]
            rise=np.median(mid[sl][rim])-np.median(mid[sl][u])
            allowed[i]=min(scores)>=.5 and rise>0
            rows.append(dict(id=i,left=scores[0],right=scores[1],rise=rise,passed=allowed[i],px=sz[i]))
        if allowed.any():
            mask=allowed[cc]
            l=split(cc*mask,v,dx,r,s,'final')[0]
            a=eligible(l,dx,r)[0]
            out[a>0]=a[a>0]+base.max()
    elif m.key.startswith('C1'):
        bright=m.key=='C1_Bright'
        v=blur(st[0].astype('f'),s)*(-1 if bright else 1)
        pad=max(1,round(r/dx))
        # Remove slowly varying illumination using a local wall-scale reference.
        field=blur(v,4*pad)
        u=v-field
        if bright:lab=base
        else:lab,rows,*_=evidence(st,m,d)
        ring=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*pad+1,)*2)
        for i,sl in enumerate(ndi.find_objects(lab),1):
            if sl is None or (not bright and i<=base.max()):continue
            roi=tuple(slice(max(0,b.start-pad),min(b.stop+pad,h)) for b,h in zip(sl,v.shape))
            x=lab[roi]==i
            y=(cv2.dilate(x.astype('B'),ring)>0)&~x
            inner=u[roi][x];outer=u[roi][y]
            step=np.median(outer)-np.median(inner)
            spread=1.4826*np.median(abs(inner-np.median(inner)))
            good=step>spread and np.median(inner)<0
            if bright:
                rows.append(dict(id=i,step=step,spread=spread,passed=good))
                if not good:out[roi][x]=0
            else:
                rec=next(t for t in rows if t['added']==i)
                rec.update(step=step,spread=spread,passed=good)
                if good:out[roi][x]=i
        if not bright:
            moved=refine(st,m,out)
            out=np.where((moved>base.max()),moved,base)
            out=eligible(out,dx,r)[0]
    return dict(Modular=base,Trial=out),rows

def archived(z):
    with np.load(D/'C3_AF555'/f'section{z}.npz') as f:
        return unpack(f,'instances').astype('i')*(unpack(f,'state')==1)

def scan():
    k='C3_AF555';m=cat[k];rows=[]
    a,b=archived(0),archived(1)
    for z in range(1,m.Z-1):
        c=archived(z+1)
        missing=(a>0)&(c>0)&(b==0)
        # Identify disappearing and returning sections by majority overlap.
        def dropped(x):
            h=np.bincount(x.ravel())
            return (np.bincount(x[missing],minlength=len(h))>h/2)[x]
        gap=missing&dropped(a)&dropped(c)
        rows.append(dict(z=z,occ=(b>0).mean(),gap=gap.mean(),lost=missing.mean()))
        a,b=b,c
    df=pd.DataFrame(rows);df.to_csv(T/'scan.csv',index=False)
    print(df.nlargest(10,'gap'),(df.gap>0).sum(),flush=True)
if __name__=='__main__':scan()
