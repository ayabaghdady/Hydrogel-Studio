"""Independent arithmetic checks using saved central-plane TIFF-equivalent PNG arrays."""
from studio.qa_runs import *
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
def check():
    rows=[]
    for p in sorted(A.iterdir()):
        if not (p/'native_counts.png').exists():continue
        def read(name):
            a=cv2.imread(str(p/(name+'.png')),-1)
            assert a is not None
            return a
        raw=read('native_counts')
        for mode in ['auto','raw']:
            truth=read('truth') if p.name.startswith('sim') else np.load(p/(mode+'_0_0.npz'))['labels']
            for rate in [0,1,5,10,20,30,50]:
                tag=f'{mode}_{rate}_0'
                r=pd.read_csv(p/(tag+'.csv')).iloc[0]
                m=cat[r.key]
                noisy0=read(f'input{rate}');filt=read(f'filtered{rate}') if mode=='auto' else noisy0
                def db0(t):
                    mse=np.sum((t.astype('d')-raw)**2)/t.size
                    return 20*np.log10(m.peak/np.sqrt(mse)) if mse else np.inf
                assert np.allclose([db0(noisy0),db0(filt)],[r.input_db,r.db])
                l=np.load(p/(tag+'.npz'))['labels']
                hit=(l>0)&(truth>0)
                assert hit.sum()==r.intersection and ((l>0)|(truth>0)).sum()==r.union
                n,m1=np.bincount(truth.ravel()),np.bincount(l.ravel())
                codes,ij=np.unique(truth[hit].astype('int64')*len(m1)+l[hit],return_counts=True)
                x,y=divmod(codes,len(m1));ok=3*ij>=n[x]+m1[y]
                g=csr_matrix((np.ones(ok.sum()),(x[ok],y[ok])),shape=(len(n),len(m1)))
                tp=(maximum_bipartite_matching(g,perm_type='column')>=0).sum()
                assert np.allclose([tp,np.count_nonzero(n[1:])-tp,np.count_nonzero(m1[1:])-tp],[r.tp,r.fn,r.fp])
                rows.append(dict(field=p.name,mode=mode,rate=rate,changed=(noisy0!=raw).sum(),tp=tp,psnr=db0(filt),different=(l!=truth).sum()))
    assert len(rows)==490
    pd.DataFrame(rows).to_csv(A/'crosscheck.csv',index=False)
    print(len(rows),'saved predictions verified')
if __name__=='__main__':check()
