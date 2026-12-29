"""Final research release. Native coordinates, no annotation dependency."""
from studio.backend import *
from studio.science import *
from studio.recovery import features2,P
from scipy.special import expit
import psutil,os
D=OUT/'release';D.mkdir(exist_ok=True)
def check():
    if (D/'STOP').exists():raise InterruptedError('STOP requested')
    if shutil.disk_usage(D).free<5*2**30:raise OSError('Less than 5 GiB free')
    while psutil.virtual_memory().available<1200*2**20:time.sleep(2)
def audit():
    print(shutil.disk_usage(D),psutil.virtual_memory())
    q=np.load(next(P.glob('C1_DsRed_Z*/layers.npz')))
    m=cat['C1_DsRed'];l=q['instances'];b=q['measured'];dx,s,r=sampling(m)
    rows=[]
    for i,sl in enumerate(nd.find_objects(l),1):
        if not sl:continue
        tile=l[sl]==i;clear=core_distance(np.pad(tile,1),dx).max()
        rows.append(dict(id=i,px=tile.sum(),clearance=clear,minimum=r,status='eligible' if (b[sl]==i).any() else 'clearance' if clear<r else 'geometry'))
    t=pd.DataFrame(rows);t.to_csv(D/'dsred.csv',index=False);print(t.groupby('status').px.agg(['size','sum','max']))
    rows=[]
    for k,m in cat.items():
        d=np.load(P/f'sim{k}_0.npz');gt=d['truth'];pred=d['Modular']
        import final_hold as sim
        sim.policy['seed']=1065928
        st,truth,*_=sim.simulate(list(cat).index(k),1);assert np.array_equal(gt,truth)
        x=features2(filtered(st,m,'auto'),m)
        coef=np.load(P/'weights.npy')
        prob,edge=np.moveaxis(expit(x@coef[:,:5].T+coef[:,5]),-1,0)
        t=pd.read_csv(P/'targets.csv')
        for h in t[(t.key==k)&(t.rate==0)&(t.method=='Modular')].itertuples():
            mask=gt==h.target
            rows.append(dict(key=k,id=h.target,matched=h.matched,parts=h.parts,coverage=h.coverage,interior=prob[mask].mean(),rim=edge[core.surface(mask)].mean()))
    d=pd.DataFrame(rows);d.to_csv(D/'map_audit.csv',index=False);print(d.groupby('matched').mean(numeric_only=True))
import shutil
if __name__=='__main__':audit()
