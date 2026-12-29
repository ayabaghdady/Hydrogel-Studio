from studio.final_engine import *
from studio.associate import Q
from scipy import ndimage as ndi

def evidence(st,m,d):
    """Enclosed low-gradient basins with surrounding positive signal. No gap closure."""
    a=st[len(st)//2];dx,s,r=sampling(m)
    v=blur(a.astype('f'),s)*(-1 if m.key=='C1_Bright' else 1)
    g=cv2.magnitude(cv2.Sobel(v,5,1,0),cv2.Sobel(v,5,0,1))
    noise=np.median(g);high=threshold_otsu(g)
    radius=max(1,round(r/dx))
    peak=cv2.dilate(g,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*radius+1,)*2))
    wall=g>np.sqrt(max(noise,.01)*max(high,.01))
    # Seed with an independent texture hypothesis, test positive intensity steps.
    l,sz,op=label(~wall)
    dist=core_distance(l>0,dx)
    clear=maxima(l,dist,len(sz))
    old=d['measured'];out=old.copy()
    rows=[];nextid=int(out.max())
    for i,sl in enumerate(ndi.find_objects(l),1):
        if not sl or clear[i]<r:continue
        tile=l[sl]==i
        coverage=(old[sl][tile]>0).mean()
        pad=max(2,round(r/dx))
        roi=tuple(slice(max(0,u.start-pad),min(u.stop+pad,h)) for u,h in zip(sl,l.shape))
        mask=l[roi]==i;rim=core.surface(mask)
        u=v[roi];band=cv2.dilate(mask.astype('B'),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*pad+1,)*2))>0
        outer=u[band&~mask]
        if not len(outer):continue
        contrast=np.median(outer)-np.median(u[mask])
        strength=(peak[roi][rim]>high).mean()
        # A local inward intensity increase suggests bright material rather than lumen.
        edge_avg=np.median(u[rim])-np.median(u[mask])
        reason='overlap' if coverage>0 else 'weak' if strength<.5 else 'polarity' if min(contrast,edge_avg)<=0 else 'supported'
        new=0
        if reason=='supported':
            nextid+=1;out[roi][mask]=nextid;new=nextid
        rows.append(dict(id=i,added=new,reason=reason,clearance=clear[i],coverage=coverage,strength=strength,contrast=contrast,edge_step=edge_avg,open_fraction=(d['state'][roi][mask]==3).mean(),x=sl[1].start,y=sl[0].start,px=mask.sum()))
    b,t,loops=eligible(out,dx,r)
    return b,rows,l,g

def refine(st,m,b):
    """Sub-resolution band movement to rising gradients. Retain the original identities and topology."""
    a=st[len(st)//2];dx,s,r=sampling(m)
    v=blur(a.astype('f'),max(.6,s*.5))*(-1 if m.key=='C1_Bright' else 1)
    out=b.copy();step=max(1,round(s))
    for i,sl in enumerate(ndi.find_objects(b),1):
        if not sl:continue
        roi=tuple(slice(max(0,u.start-step-3),min(u.stop+step+3,h)) for u,h in zip(sl,b.shape))
        x=b[roi]==i;u=v[roi]
        if x.sum()<2:continue
        # The signed distance gradient points toward surrounding material.
        dist=ndi.distance_transform_edt(~x)-ndi.distance_transform_edt(x)
        dy,dx0=np.gradient(ndi.gaussian_filter(dist,1))
        gy,gx=np.gradient(u)
        rise=ndi.gaussian_filter(dx0*gx+dy*gy,.65)
        y,z=np.where((dist>0)&(dist<=step))
        if not len(y):continue
        norm=np.maximum(.01,np.hypot(dy[y,z],dx0[y,z]))
        back=ndi.map_coordinates(rise,[y-dy[y,z]/norm,z-dx0[y,z]/norm],order=1,mode='nearest')
        hit=(rise[y,z]>0)&(rise[y,z]>back)
        trial=x.copy();trial[y[hit],z[hit]]=True
        trial=ndi.binary_propagation(x,mask=trial)
        other=(out[roi]>0)&(out[roi]!=i)
        if (ndi.binary_dilation(trial&~x)&other).any():continue
        if ndi.label(trial)[1]!=1 or ndi.label(~trial)[1]!=ndi.label(~x)[1]:continue
        if trial[0].any() or trial[-1].any() or trial[:,0].any() or trial[:,-1].any():continue
        out[roi][trial]=i
    return out

def analyze(st,m):
    d=run0(st,m,mode='raw')
    add,rows,l,g=evidence(st,m,d)
    return dict(Modular=d['measured'],Refined=refine(st,m,d['measured']),Combined=refine(st,m,add)),rows,l,g,d
