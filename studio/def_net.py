"""Two-scale patch convolution and pointwise ReLU head. CPU, independent synthetic training."""
from studio.def_cover import *
from auto_methods import params
from scipy.special import expit
from functools import lru_cache
weights=F/'conv.npz'
def inputs(a,m):
    r=params[m.key]['sigma']/m.dx
    x=a.astype('f')*(-1 if m.key=='C1_Bright' else 1)
    lo,hi=np.percentile(x,[2,98])
    x=np.clip((x-lo)/max(1,hi-lo),-.5,1.5)
    y=cv2.GaussianBlur(x,(0,0),max(.5,r))
    return np.pad(np.stack([y,y-cv2.blur(y,(2*round(10*r)+1,)*2)],2),((round(4*r)+1,)*2,)*2+((0,0),),mode='reflect'),r
def patches(pair,i,j):
    y,r=pair;b=round(4*r)+1
    return np.column_stack([y[i+b+u*d,j+b+v*d] for d in (max(1,round(r)),max(1,round(4*r))) for u in (-1,0,1) for v in (-1,0,1)])
def train():
    rng=np.random.default_rng(81451)
    X=[];Y=[]
    for h in range(15):
        for j,m in enumerate(cat.values()):
            def texture(m,z):
                return [np.clip(rng.normal(.45*m.peak,.18*m.peak,(540,580)),0,m.peak)]
            env=dict(sim.simulate.__globals__,stack=texture,policy=dict(sim.policy,seed=817100+h*1000))
            a,l,part,ext,*_=types.FunctionType(sim.simulate.__code__,env)(j,h%3)
            a=noisy(a,m,[0,1,5,10,20][h%5],h*100+j)[0]
            if h%2:a=cv2.medianBlur(a,3)
            i,k=rng.integers(0,len(l),(2,2500))
            X.append(patches(inputs(a,m),i,k));Y.append(((l>0)|part|ext)[i,k,None])
    x=np.vstack(X);y=np.vstack(Y).astype('f')
    n=60*2500
    w=[rng.normal(0,np.sqrt(2/i),(i,j)).astype('f') if i>1 else np.zeros((1,j),'f') for i,j in [(36,24),(1,24),(24,12),(1,12),(12,1),(1,1)]]
    u=[0]*6;v=[0]*6;hist=[]
    for t in range(1,1801):
        ids=rng.integers(n,size=512);p=x[ids]
        a=np.maximum(0,p@w[0]+w[1]);b=np.maximum(0,a@w[2]+w[3])
        e=(expit(b@w[4]+w[5])-y[ids])/len(p)
        f=(e@w[4].T)*(b>0);g=(f@w[2].T)*(a>0)
        for i,d in enumerate([p.T@g,g.sum(0),a.T@f,f.sum(0),b.T@e,e.sum(0)]):
            u[i]=.9*u[i]+.1*d;v[i]=.999*v[i]+.001*d*d
            w[i]-=.003*u[i]/(1-.9**t)/(np.sqrt(v[i]/(1-.999**t))+1e-8)
        if t%300==0:
            q=forward(x[n:],w);hist.append([t,float(((q-y[n:])**2).mean())])
    pd.DataFrame(hist,columns=['step','dev_brier']).to_csv(F/'training.csv',index=False)
    np.savez(weights,*w)
def forward(x,w):
    return expit(np.maximum(0,np.maximum(0,x@w[0]+w[1])@w[2]+w[3])@w[4]+w[5])
@lru_cache(None)
def trained():
    with np.load(weights) as data:return list(data.values())
def neural(st,m,separate=True):
    a=st[len(st)//2];pair=inputs(a,m);prob=np.empty(a.shape,'f')
    for start in range(0,len(a),96):
        tile=prob[start:start+96];i,j=np.indices(tile.shape)
        tile[:]=forward(patches(pair,i.ravel()+start,j.ravel()),trained()).reshape(tile.shape)
    cc=ndi.label(prob>=.5)[0]
    opened=(cc>0)&np.isin(cc,np.unique(np.r_[cc[0],cc[-1],cc[:,0],cc[:,-1]]))
    cc[opened]=0
    yield 'Conv',dict(labels=cc,body=cc>0,opened=opened,probability=prob)
    if separate:
        dx,s,rad=sampling(m)
        l,mk,_=stable_split(cc,prob,dx,rad,s,'final')
        yield 'ConvWS',dict(labels=l,body=l>0,opened=opened,probability=prob,markers=mk)
if __name__=='__main__':
    if not weights.exists():train()
    print(pd.read_csv(F/'training.csv'))
    print([(k,d['labels'].max()) for k,d in neural(get_case(0,0)[0],cat['C1_Bright'])])
