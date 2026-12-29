from repair_fields import *
M=root/'results/modular_audit'
M.mkdir(exist_ok=True)
focus=[('C2_AF555',112),('C2_AF555',163),('C3_AF555',217),('C3_AF555',299)]
def nt(st,m,z,r):return noisy(st,m,r,340700+z+1000*r) if r else st
def scene(job):
    k,z=job;m=cat[k];st=stack(m,z)
    rows=[]
    for r in [0,5,10]:
        a=nt(st,m,z,r);d=repaired(a,m,debug=True)
        v,low,cc,dist,cores,op=d['trace']
        mk,n=nd.label(cores)
        rail=(denoise(a[1],m,'auto',1)==m.peak)
        holes=nd.binary_fill_holes(cc>0)&(cc==0)
        q=d['ev'].groupby('parent').measurable.sum()
        rows.append(dict(key=k,z=z,rate=r,parents=np.unique(cc).size-1,holes=nd.label(holes)[1],peaks=nd.label((dist>0)&(dist==nd.maximum_filter(dist,5)))[1],residual_peak=rail.sum(),max_children=q.max(),**d['rec']))
        if r==5:np.savez_compressed(M/f'{k}_{z}_old5.npz',cc=cc,markers=mk,labels=d['l'],holes=holes,rail=rail)
    return rows
def loss():
    rows=[]
    for p in (F/'holdout').iterdir():
        k=p.name.rsplit('_',1)[0];m=cat[k];rad=sampling(m)[2]
        with np.load(p/'truth.npz') as data:
            st=data['st'];gt=data['labels']
        d=repaired(st,m,debug=True);e=d['ev'];cc=d['trace'][2]
        keep=np.ones(len(e),bool)
        def record(name,l):
            match0=assign(*overlap(gt,l)[:3],.5)
            rows.append(dict(case=p.name,key=k,stage=name,tp=len(match0),pred=np.unique(l).size-1))
        record('1 parents',cc);record('2 split',d['all_labels'])
        for name,rule in [('3 clearance',e.radius_um>=rad),('4 persistence',e.persistence>.5),('5 rim',e.edge>.5),('6 contrast',e.contrast>0)]:
            keep &= rule.to_numpy()
            l=d['all_labels'];record(name,l*np.isin(l,e.id[keep]))
        record('7 valid fit',d['l'])
    t=pd.DataFrame(rows);t.to_csv(M/'loss.csv',index=False)
    print(t.groupby('stage')[['tp','pred']].sum())
if __name__=='__main__':
    loss()
    with ProcessPoolExecutor(3) as pool:t=pd.DataFrame(sum(pool.map(scene,focus),[]))
    t.to_csv(M/'trace.csv',index=False);print(t[['key','z','rate','parents','holes','peaks','markers','objects','max_children','residual_peak']].to_string(index=False))
