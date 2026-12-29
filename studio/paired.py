from studio.backend import ROOT
from studio.science import *
from eval_cases import run_methods
from eval_metrics import assign
from final_tables import summarize
from matplotlib.figure import Figure
def old(st,m):
    yield from run_methods(st,m)
    for k,l in [('Frozen',detect(st,m)['labels']*detect(st,m)['body']),('Repair',repaired(st,m)['l'])]:
        yield k,l,core.surface(l>0)
def trial(k):
    m=cat[k];data=np.load(S/f'generated_{k}.npz');st=data['st'];gt=data['truth']
    rows=[]
    for h in pd.read_csv(S/f'generated_{k}.csv').query("mode=='auto' and method=='Modular'").itertuples():
        a=noisy(st,m,h.rate,h.seed);q=filtered(a,m,'auto')
        for name,l,edge in old(q,m):
            rec=dict(method=name,native=False,key=k,z=h.z,rate=h.rate,mode='auto',seed=h.seed,input_db=h.input_db,db=h.db)
            rows.append(compare_one(gt,l,measure(gt,m.dx),measure(l,m.dx),edge,core.surface(gt>0),m,rec,[])[0])
    return rows
if __name__=='__main__':
    with ProcessPoolExecutor(2) as pool:rows=sum(pool.map(trial,cat),[])
    df=pd.read_csv(S/'trials.csv')
    df=pd.concat([pd.DataFrame(rows),df[(~df.native)&(df['mode']=='auto')]])
    assert len(df)==490
    df.to_csv(S/'paired.csv',index=False)
    summary=summarize(df,['method','rate'])
    summary.to_csv(S/'paired_summary.csv',index=False)
    print(summary.query('rate==0')[['method','precision','recall','f1','iou']])
    fig=Figure(figsize=(13,16),layout='constrained')
    for ax,k in zip(fig.subplots(5,3),cat):
        d=np.load(S/f'generated_{k}.npz');a=d['truth']
        for w,name in zip(ax,['Modular','Supported','Logistic']):
            l=d[name];x,y,iou,_=overlap(a,l);pairs=assign(x,y,iou,.5)
            bg=d['st'][len(d['st'])//2].astype(float)
            rgb=np.repeat(((bg-bg.min())/max(1,np.ptp(bg)))[:,:,None],3,axis=2)
            for mask,c in [(l>0,[.1,.85,.66]),((l>0)&~np.isin(l,[j for i,j in pairs]),[1,.25,.18]),((a>0)&~np.isin(a,[i for i,j in pairs]),[1,.74,.1])]:
                rgb[mask]=.35*rgb[mask]+.65*np.asarray(c)
            w.imshow(rgb);w.set_title(f'{k}   {name}');w.axis('off')
    fig.suptitle('Clean synthetic   •   matched teal   /   extra red   /   missed gold (shown on top)')
    fig.savefig(S/'matches.png')
