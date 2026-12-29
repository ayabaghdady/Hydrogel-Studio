"""Add-only parent recovery. Original measured objects never enter the classifier."""
from studio.backend import OUT
from studio.science import *
from scipy.special import expit
from scipy.optimize import minimize
P=OUT/'recovery'
P.mkdir(exist_ok=True)
def features2(st,m):
    dx,s,r=sampling(m)
    sign=-1 if m.key=='C1_Bright' else 1
    v=blur(st[len(st)//2].astype('f'),s)*sign
    local=blur(v,5*s)
    a,b=np.percentile(v,[5,95]);den=max(1,b-a)
    g=cv2.magnitude(cv2.Sobel(v,-1,1,0),cv2.Sobel(v,-1,0,1))*s/den
    return np.stack([(v-a)/den,(local-v)/den,g,(blur(v,2*s)-v)/den,(blur(st.mean(0).astype('f'),s)*sign-v)/den],axis=-1).clip(-5,5)
def train():
    rows=[];rng=np.random.default_rng(7461)
    for k,m in cat.items():
        for i in range(3):
            with np.load(F/'holdout'/f'{k}_{i}'/'truth.npz') as a:
                st=a['st'];gt=a['labels']>0
            for rate in [0,10]:
                x=features2(filtered(noisy(st,m,rate,8130+i),m,'auto'),m)
                rim=nd.binary_dilation(core.surface(gt),iterations=max(1,round(sampling(m)[1])))
                pick=rng.choice(gt.size,2400,replace=False)
                rows.append(np.column_stack((x.reshape(-1,5)[pick],gt.ravel()[pick],rim.ravel()[pick])))
    data=np.vstack(rows)
    X=np.column_stack([data[:,:5],np.ones(len(data))]);coef=[]
    for y in data[:,5:].T:
        w=.5/np.where(y==1,y.mean(),1-y.mean())
        def fun(b):
            z=X@b
            return w@(np.logaddexp(0,z)-y*z)+b@b,X.T@(w*(expit(z)-y))+2*b
        fit=minimize(fun,np.zeros(6),jac=True,method='L-BFGS-B')
        assert fit.success
        coef.append(fit.x)
    np.save(P/'weights.npy',coef)
    print(len(data),data[:,5:].sum(0))
def recover(st,m,base=None):
    if base is None:base=run0(st,m,mode='raw')
    a=base['instances'];dx,s,r=sampling(m)
    w=classical0(st,m,'Watershed')
    o=classical0(st,m,'Otsu')
    # Only complete independent enclosures. No bridge or dilation of the output.
    l=w['labels']*w['body']
    coef=np.load(P/'weights.npy').astype('f')
    x=features2(st,m)
    pin,pedge=np.moveaxis(expit(x@coef[:,:5].T+coef[:,5]),-1,0)
    sob=x[:,:,2];hi=core.threshold_otsu(sob)
    u=np.uint8(np.clip(x[:,:,0]*255,0,255))
    h=hi*255/s
    edge=(sob>hi)|(cv2.Canny(u,h/2,h,L2gradient=True)>0)
    near=cv2.dilate(edge.astype('B'),np.ones((3,3),'B'))>0
    # Allow intensity-supported boundary extension only into unassigned pixels.
    free=(a==0)&(l==0)&o['body']&~edge
    adj=cv2.dilate(l.astype('f'),np.ones((3,3),'B')).astype(int)
    grow=free&(adj>0)&(x[:,:,1]>0)
    l[grow]=adj[grow]
    border=(l>0)&(l!=cv2.erode(l.astype('f'),np.ones((3,3),'B')))
    n=int(l.max())+1
    def avg(v,mask):
        j=l[mask]
        return np.bincount(j,weights=v[mask],minlength=n)/np.maximum(1,np.bincount(j,minlength=n))
    body=l>0
    allowed=(avg(a>0,body)==0)&(avg(x[:,:,1],body)>0)
    support=avg(near,border)
    plain=allowed&(support>=.5)&(avg(o['body'],body)>=.5)
    extra=allowed&(avg(pin,body)>=.5)&(avg(pedge,border)>=.5)&(support>=.25)
    plain[0]=extra[0]=False
    def pack(good):
        add=l*good[l]
        new=np.where(add>0,add+int(a.max()),a).astype('i')
        sel,t,loops=eligible(new,dx,r)
        state=base['state'].copy();state[add>0]=2;state[sel>0]=1
        return dict(base,instances=new,region=nd.label(new>0)[0],measured=sel,objects=t,loops=loops,state=state,
            probability=pin,rim_score=pedge,added=add>0,declined=(l>0)&~good[l]&(a==0),pathway='proposal recovery')
    return pack(plain),pack(plain|extra)
if __name__=='__main__':train()
