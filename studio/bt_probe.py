from studio.qa_runs import *
from mod_native import metric
from mod_model import region,eligible,split
from eval_metrics import assign
B=OUT/'boundary_trial';B.mkdir(exist_ok=True)
gates=pd.read_csv(M/'gates.csv')
def trans(k,z):
    m=cat[k];st=stack(m,z);a=st[:,768:1280,768:1280].copy()
    shifted=next(t[1] for t in stress(a,m) if t[0]=='translate')
    assert np.array_equal(a[:,:-9,:-13],shifted[:,9:,13:])
    rows=[]
    for name,q in [('original',a),('reflected',shifted),('real_context',st[:,759:1271,755:1267].copy())]:
        d=run0(q,m);l=d['measured'];v=region(q,m)[2]
        if name=='original':old=l;u=v;th=d['threshold']
        x,y=align(old,l,'translate') if name!='original' else (old,l)
        edge=0 if name=='original' else np.mean(abs(u[40:-49,40:-53]-v[49:-40,53:-40]))
        cc,_,_=label(v<=th)
        t=split(cc,v,sampling(m)[0],sampling(m)[2],sampling(m)[1],'final')[0]
        fixed=eligible(t,m.dx,sampling(m)[2])[0]
        fixed=fixed if name=='original' else fixed[9:,13:]
        rows.append(dict(key=k,z=z,test=name,threshold=d['threshold'],interior_difference=edge,fixed_count=metric(x,fixed,m.dx)['count'],**metric(x,y,m.dx)))
        png(B/f'{k}_{z}_{name}.png',overlay(q[1],l,state=d['state'],tab=d['objects']))
        np.savez_compressed(B/f'{k}_{z}_{name}.npz',labels=l,markers=d['markers'],region=d['region'],v=v)
    return rows
def audit():
    rows=[];events=[];transforms=[]
    for r in gates[~gates.passed].itertuples():
        k=r.key;z=r.z;m=cat[k];p=M/f'{k}_{z}'
        if r.failures=='translate':transforms+=trans(k,z)
        for rate in ([0,5,10] if not r.noise5_10 else [0]):
            with np.load(p/f'labels{rate}.npz') as f:
                a=f['region'];l=f['measured'];mk=f['markers'];state=f['state']
                assert f['lengths'].sum()==len(f['points'])
            if rate==0:old=l
            x,y,v,_=overlap(old,l);pairs=assign(x,y,v,.5)
            for tag,b,ids in [('lost',old,[i for i,j in pairs]),('extra',l,[j for i,j in pairs])]:
                for i in np.setdiff1d(np.unique(b[b>0]),ids):
                    yy,xx=np.where(b==i)
                    events.append(dict(key=k,z=z,rate=rate,kind=tag,id=i,x=xx.mean(),y=yy.mean(),area=len(yy)*m.dx**2,open=(state[yy,xx]==3).mean(),unresolved=(state[yy,xx]==2).mean()))
            raw=np.load(D/k/f'in{z}.npz')['raw']
            out=overlay(raw,l,state=state)
            out[cv2.dilate((mk>0).astype('B'),np.ones((7,7),'B'))>0]=(0,0,255)
            png(B/f'{k}_{z}_markers{rate}.png',out)
            for i,sl in enumerate(ndi.find_objects(a),1):
                if sl is None:continue
                q=a[sl]==i;ids=np.unique(l[sl][q]);ids=ids[ids>0]
                if not len(ids):continue
                mm=mk[sl][q]
                rows.append(dict(key=k,z=z,rate=rate,parent=i,pixels=q.sum(),markers=len(np.unique(mm[mm>0])),n=len(ids),ids=' '.join(map(str,ids)),holes=ndi.label(ndi.binary_fill_holes(q)&~q)[1]))
            print(k,z,rate,flush=True)
    for name,t in zip(['parents','events','translation'],[rows,events,transforms]):pd.DataFrame(t).to_csv(B/f'{name}.csv',index=False)
    print(pd.DataFrame(transforms).to_string(index=False))
    for k,m in cat.items():print(k,sampling(m),params[k]['sigma']/m.dx,params[k]['noise'])
if __name__=='__main__':audit()
