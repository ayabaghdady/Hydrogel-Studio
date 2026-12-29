import sys
sys.path.insert(0,'src')
from science import *
from scipy.optimize import minimize


def train():
    xx=[];yy=[]
    for j in range(5):
        k=fields[j]['key'];m=cat[k]
        for i in range(3):
            with np.load(F/'holdout'/f'{k}_{i}'/'truth.npz') as data:
                st=data['st'];gt=data['labels']
            for r in [0,5,20]:
                d=detect2d(noisy(st,m,r,1937+j*100+i*30+r),m)
                a=d['measured'];t=d['objects']
                if not len(t):continue
                x,y,v,_=overlap(gt,a)
                xx.extend(features(t,sampling(m)[2]))
                yy.extend(np.isin(t.id,y[v>=.5]))
    x=np.asarray(xx);y=np.asarray(yy,dtype=float)
    mu=x.mean(0);sd=x.std(0);sd[sd<1e-10]=1
    z=np.column_stack(((x-mu)/sd,np.ones(len(y))))
    w=.5/np.where(y==1,y.mean(),1-y.mean())
    def loss(b):
        return w@(np.logaddexp(0,z@b)-y*(z@b))+.5*(b[:-1]@b[:-1])
    fit=minimize(loss,np.zeros(z.shape[1]),method='L-BFGS-B')
    assert fit.success
    result=dict(mean=mu.tolist(),std=sd.tolist(),coef=fit.x[:-1].tolist(),bias=fit.x[-1],n=len(yy),positives=int(sum(yy)))
    print(result)
    (S/'logistic.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__':train()

