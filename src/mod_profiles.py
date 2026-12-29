from mod_trace import *
def profile(job):
    k,z=job
    if isinstance(z,str):
        a=np.load(F/'holdout'/z/'truth.npz')['st']
    else:a=stack(cat[k],z)
    m=cat[k];_,s,rad=sampling(m);sig=params[k]['sigma']/m.dx
    v=blur(a[len(a)//2].astype('f'),2*s)
    t=robust(v,1);u=core.threshold_otsu(v)
    r=smooth(a[len(a)//2],params[k]);w=core.threshold_otsu(r);w=w+(locked(dict(key=k))['Otsu']['f']-1)*abs(w)
    row=dict(key=k,z=z,median=np.median(v),mad=t,otsu=u)
    for name,b in [('robust',v<=t),('global',v<=u),('relative',r<=w)]:
        l,sz,op=label(b);row[name]=np.mean(core_distance(l>0,m.dx)>=rad)
    return row
if __name__=='__main__':
    jobs=[j for j in native_jobs if j[0].startswith(('C2','C3'))]+[(k,k+'_'+str(i)) for k in list(cat)[2:] for i in range(3)]
    with ProcessPoolExecutor(3) as pool:d=pd.DataFrame(pool.map(profile,jobs))
    d.to_csv(M/'profiles.csv',index=False);print(d.round(3).to_string(index=False))
