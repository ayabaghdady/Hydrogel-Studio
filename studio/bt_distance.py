"""Reproduce watershed tie sensitivity within split, isolate double-precision EDT."""
from studio.bt_repeat import *
import types
def run():
    k='C2bis_AF555';m=cat[k];p=A/('sim2_'+k)
    st=np.load(p/'truth.npz')['stack']
    seed=int(pd.read_csv(p/'raw_5_1.csv').iloc[0].seed)
    b=noisy(st,m,5,seed)
    rows=[];dx,s,r=sampling(m)
    cc,op,v,route,t=region(b,m,mode='raw')
    exact=np.maximum(ndi.distance_transform_edt(cc>0)-np.sqrt(.5),0)*dx
    for use in (False,True):
        def distance(q,h):
            d=(np.maximum(ndi.distance_transform_edt(q)-np.sqrt(.5),0)*h).astype('f') if use else core_distance(q,h)
            rec.update(dist=sha(d),max_error_um=abs(d-exact).max())
            return d
        def divide(x,mk,mask):
            w=watershed(x,mk,mask=mask)
            rec.update(markers=sha(mk),watershed=sha(w))
            return w
        fn=types.FunctionType(split.__code__,dict(split.__globals__,core_distance=distance,watershed=divide))
        for i in range(24):
            rec=dict(mode='scipy' if use else 'original',repeat=i)
            out=fn(cc,v,dx,r,s,'final')[0];l=eligible(out,dx,r)[0]
            rec.update(count=len(np.unique(l))-1,labels=sha(l))
            rows.append(rec)
    df=pd.DataFrame(rows);df.to_csv(B/'distance.csv',index=False)
    print(df.groupby(['mode','dist','watershed','count']).size().to_string())
    print(df.groupby('mode').max_error_um.max())
if __name__=='__main__':run()
