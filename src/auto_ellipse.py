"""Direct constrained ellipse fit in normalized physical coordinates."""
import numpy as np
def axes(xy):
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
        return 2*scale*max(radii),2*scale*min(radii),angle,np.sqrt(np.mean(residual**2))
    raise ValueError('No real ellipse')
def check():
    t=np.linspace(0,2*np.pi,180,endpoint=False)
    for angle in [0,.5,1.9]:
        u,v=np.cos(angle),np.sin(angle)
        d=axes(np.column_stack([7*np.cos(t),3*np.sin(t)])@np.array([[u,v],[-v,u]])+[32,800])
        np.testing.assert_allclose(d[:2],[14,6],atol=1e-8)
        assert abs(np.sin(d[2]-angle))<1e-8 and d[3]<1e-8

