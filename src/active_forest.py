"""Histogram random forest. Each tree uses a bootstrap and two random features per node."""
import numpy as np
def bins(x):return np.clip(x*64,0,63).astype('B')
def fit(X,y,seed,n=32,depth=9,leaf=40):
    X=bins(X);y=(np.asarray(y)==1).astype(int);rng=np.random.default_rng(seed)
    model=np.zeros((n,2**(depth+1),3),'f')
    for tree in model:
        def grow(ids,node):
            pos=y[ids].sum();total=len(ids)
            tree[node]=[-1,-1,pos/total]
            if node>=2**depth or total<2*leaf or pos in (0,total):return
            best=0
            for f in rng.choice(X.shape[1],2,replace=False):
                z=X[ids,f]
                count=np.bincount(z,minlength=64).cumsum()
                yes=np.bincount(z,weights=y[ids],minlength=64).cumsum()
                ok=(count>=leaf)&(total-count>=leaf)
                # Gini gain up to a constant at this node.
                gain=np.where(ok,(yes*total-count*pos)**2/np.maximum(count*(total-count),1),0)
                k=gain.argmax()
                if gain[k]>best:best=gain[k];feature=f;cut=k
            if best>0:
                tree[node,:2]=[feature,cut]
                left=X[ids,feature]<=cut
                grow(ids[left],node*2);grow(ids[~left],node*2+1)
        grow(rng.integers(len(X),size=len(X)),1)
    return model
def votes(model,X):
    flat=bins(X.reshape(-1,X.shape[-1]))
    def batch(x):
        result=np.zeros(len(x),'f')
        for tree in model:
            def walk(ids,node):
                f,k,p=tree[node]
                if f<0:result[ids]+=p;return
                below=x[ids,int(f)]<=k
                if below.any():walk(ids[below],node*2)
                if not below.all():walk(ids[~below],node*2+1)
            walk(np.arange(len(x)),1)
        return result/len(model)
    return np.concatenate([batch(x) for x in np.array_split(flat,max(1,len(flat)//262144))]).reshape(X.shape[:-1])
def scalar(model,x):
    ps=[]
    for tree in model:
        i=1
        while tree[i,0]>=0:
            f,k,_=tree[i]
            i=2*i+int(min(63,int(64*x[int(f)]))>k)
        ps.append(tree[i,2])
    return np.mean(ps)

