"""Direct constrained ellipse fit in normalized physical coordinates."""
import numpy as np
def fit_center(xy):
    scale=np.std(xy-xy.mean(0))
    x,y=((xy-xy.mean(0))/scale).T
    q=np.column_stack([x*x,x*y,y*y])
    r=np.column_stack([x,y,np.ones_like(x)])
    T=-np.linalg.lstsq(r,q,rcond=None)[0]
    M=q.T@(q+r@T)
    C=np.array([[0,0,2],[0,-1,0],[2,0,0]])
    _,vectors=np.linalg.eig(np.linalg.solve(C,M))
    for v in vectors.T:
        if np.max(abs(v.imag))>1e-8:continue
        a,b,c=v.real
        if 4*a*c-b*b<=0:continue
        h,j,k=T@v.real
        Q=np.array([[a,b/2],[b/2,c]])
        center=np.linalg.solve(Q,-np.array([h,j])/2)
        lam,U=np.linalg.eigh(Q)
        radii2=(center@Q@center-k)/lam
        if min(radii2)<=0:continue
        radii=np.sqrt(radii2);major=radii.argmax()
        angle=np.arctan2(U[1,major],U[0,major])%np.pi
        residual=np.linalg.norm(((np.column_stack([x,y])-center)@U)/radii,axis=1)-1
        return (*list(center*scale+xy.mean(0)),scale*max(radii),scale*min(radii),angle,np.sqrt(np.mean(residual**2)))
    raise ValueError('No real ellipse')

from phys_model import *
from skimage.measure import find_contours
def morphology(l,dx):
    obs=[];points=[];lengths=[]
    for j,sl in enumerate(nd.find_objects(l),1):
        if not sl:continue
        tile=l[sl]==j
        curves=find_contours(np.pad(tile,1),.5)
        per=0;best=-1
        for c in curves:
            xy=c[:,::-1]+[sl[1].start-1,sl[0].start-1]
            assert np.allclose(xy[0],xy[-1])
            points.append(np.column_stack([np.full(len(c),j),xy]));lengths.append(len(c))
            per+=np.linalg.norm(np.diff(xy,axis=0),axis=1).sum()*dx
            ar=abs(np.dot(xy[:-1,0],xy[1:,1])-np.dot(xy[1:,0],xy[:-1,1]))
            if ar>best:outer=xy;best=ar
        area=tile.sum()*dx**2
        x=y=a=b=theta=rms=np.nan
        if len(outer)>=6:
            try:x,y,a,b,theta,rms=fit_center(outer[:-1]*dx)
            except (ValueError,np.linalg.LinAlgError,ArithmeticError):pass
        obs.append(dict(id=j,px=tile.sum(),area=area,x_um=x,y_um=y,x_px=x/dx,y_px=y/dx,a=a,b=b,angle_deg=np.degrees(theta) if a>b*(1+1e-8) else np.nan,ellipse=np.pi*a*b,aspect=a/b if b>0 else np.nan,circularity=4*np.pi*area/per**2,perimeter=per,radial_rms=rms,loops=len(curves)))
    return pd.DataFrame(obs),dict(points=np.concatenate(points) if points else np.empty((0,3)),lengths=np.array(lengths))
def summary(l,dx):
    tab,_=morphology(l,dx)
    total=l.size*dx**2
    out=dict(count=len(tab),density=len(tab)*1e6/total,occupancy=(l>0).mean(),total_area=np.count_nonzero(l)*dx**2)
    for k in ['a','b','area','ellipse','aspect','circularity','perimeter']:
        out['mean_'+k]=tab[k].mean() if len(tab) else np.nan
    return out,tab
def test():
    t=np.linspace(0,2*np.pi,240,endpoint=False)
    for angle in [0,.5,1.9]:
        u,v=np.cos(angle),np.sin(angle)
        d=fit_center(np.column_stack([7*np.cos(t),3*np.sin(t)])@np.array([[u,v],[-v,u]])+[32,800])
        np.testing.assert_allclose(d[:4],[32,800,7,3],atol=1e-8)
        assert abs(np.sin(d[4]-angle))<1e-8 and d[5]<1e-8
    print('ellipse controls passed')
if __name__=='__main__':test()
