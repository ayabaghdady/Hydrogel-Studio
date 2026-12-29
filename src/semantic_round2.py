"""Run with three reviewed semantic exports. No inference over the full catalog."""
from active_native import *
from pathlib import Path
import sys
def require(ok,why):
    if not ok:raise ValueError(why)
def raster(entries,classes):
    a=np.zeros(1024**2,'B');end=0
    for start,n,k in entries:
        require(all(type(x)==int for x in (start,n,k)) and end<=start<start+n<=len(a) and k in classes,'Invalid semantic runs')
        end=start+n;a[start:end]=k
    return a.reshape(1024,1024)
def labels(d,t):
    require(d.get('schema')==1 and d.get('status')=='draft' and d.get('assistedRound')=='active01' and all(d.get(k)==val for k,val in t.items()),'Source mismatch')
    require(d.get('reviewer','').strip() and t['role']=='development_only','Reviewer or role missing')
    e=d['reviewV2'];rf=d['rfSemantic']
    require(rf['policy']=='manual-pixel-v1','No semantic approval policy')
    require(all(e['reviewed'].get(k) is True for k in ('0','3')),'Review targets 1 and 4 after painting')
    a=raster(rf['runs'],(1,2))
    bounds=np.zeros_like(a,bool)
    for row in pd.read_csv(O/'queue.csv').itertuples():
        if row.name==t['name'] and row.priority in (1,4):
            bounds[row.y-64:row.y+64,row.x-64:row.x+64]=True
    require(not a[~bounds].any(),'Outside requested targets')
    # No ordinary mask or proposal pixel may be a semantic training sample.
    for runs_ in (d['runs'],e['owner'],e['partial']):
        for start,n,*_ in runs_:
            require(type(start)==type(n)==int and 0<=start<start+n<=a.size and not a.ravel()[start:start+n].any(),'Conflicting label or proposal')
    return a
def baseline():
    check_split({'development':[t['name'] for t in fields]})
    docs=[root/'data/annotations'/n for n in files]
    data=[sparse(f) for f in docs]
    rng=np.random.default_rng(seed);xs=[];ys=[];rows=[]
    for k,(c,b,use) in enumerate(data):
        t=fields[k];m=cat[t['key']];p=params[m.key]
        assert json.loads(docs[k].read_text())['name']==t['name']
        other=data[1-k][0]
        bad=((c==1)&(other==2))|((c==2)&(other==1))
        # Conservative review exclusion of unmatched and high-conflict objects.
        use &= ~np.isin(b,[[2,3,7],[9,7,5]][k])
        use &= ~nd.binary_dilation(bad,iterations=3)
        stack,maps=audit(t);a=stack[0]
        sign=-1 if k==0 else 1
        X=predictors(a,p,sign,m.peak,maps)
        np.testing.assert_array_equal(X,predictors(a,p,sign,m.peak))
        for cls in [1,2]:
            ok=nd.binary_erosion(use&(c==cls),iterations=2)
            loc=np.flatnonzero(ok)
            take=rng.choice(loc,12000,replace=False)
            xs.append(X.reshape(-1,len(names))[take]);ys.extend([cls]*len(take))
            rows.append([t['key'],cls,len(loc),len(take),np.median(a[ok]),sha(docs[k])])

    require(list(pd.read_csv(O/'training.csv').sha256)==[r[-1] for r in rows],'Original annotation changed')
    return xs,ys
def metrics(q,t,round_,masktype):
    for threshold in (.4,.5,.6):
        b=q>threshold
        l,n=nd.label(b);sizes=np.bincount(l.ravel())
        frame=np.unique(np.r_[0,l[0],l[-1],l[:,0],l[:,-1]])
        sizes[frame]=0
        yield dict(name=t['name'],round=round_,method=masktype,threshold=threshold,occupancy=b.mean(),
            enclosed=np.count_nonzero(sizes),largest_um2=sizes.max()*t['dx']**2,frame_fraction=b.mean()-sizes.sum()/b.size,
            singleton_count=(sizes==1).sum())
def compare(rf,out):
    summary=[];change=[]
    for t in fields:
        name=t['name'];m=cat[t['key']];p=params[m.key]
        stack,maps=audit(t)
        raw,q=predict(rf,m,stack,maps)
        np.savez_compressed(out/(name+'.npz'),raw=raw,context=q)
        with np.load(O/(name+'.npz')) as file:old=file['context']
        with np.load(H/(name+'.npz')) as f:wall=f['Otsu_barrier']
        if m.key=='C1_Bright':wall=~wall
        for j,s in enumerate([old,q],1):
            hybrid=nd.gaussian_filter(s,p['width_um']/(2*m.dx));hybrid[wall]=0
            for k,x in [('Forest',s),('Hybrid',hybrid)]:summary.extend(metrics(x,t,j,k))
        change.append(dict(name=name,flipped=((q>.5)!=(old>.5)).mean(),before=(np.abs(old-.5)<.1).mean(),after=(np.abs(q-.5)<.1).mean()))
    pd.DataFrame(summary).to_csv(out/'development_comparison.csv',index=False)
    pd.DataFrame(change).to_csv(out/'development_change.csv',index=False)
def main():
    exports={}
    for t in fields[2:]:
        options=list((root/'data/annotations').glob(t['name']+'_semantic01_*.json'))
        if len(options)!=1:
            print(t['name'],'needs one explicit current export, found',len(options));continue
        f=options[0];a=labels(json.loads(f.read_text(encoding='utf-8-sig')),t)
        exports[t['name']]=(a,sha(f))
    if len(exports)!=3:
        print('WAITING. No fit.');return
    rng=np.random.default_rng(seed+1)
    xs,ys=baseline();rows=[]
    require(np.array_equal(fit(np.concatenate(xs),ys,seed),np.load(O/'forest.npy')),'Baseline reproduction failed')
    for t in fields[2:]:
        a,digest=exports[t['name']];m=cat[t['key']]
        stack,maps=audit(t)
        X=predictors(stack[1],params[m.key],1,m.peak,maps)
        for k in (1,2):
            ix=np.flatnonzero(a==k)
            # Sample only approved pixels. No erosion of thin semantic strokes.
            take=rng.choice(ix,min(len(ix),12000),replace=False)
            xs.append(X.reshape(-1,len(names))[take]);ys.extend([k]*len(take))
            rows.append([t['name'],digest,k,len(ix),len(take)])
    counts=[sum(r[-1] for r in rows if r[2]==k) for k in (1,2)]
    require(min(counts)>0,'Both AF555 classes need reliable evidence across the three fields')
    out=ML/'semantic_round2';out.mkdir(exist_ok=False)
    pd.DataFrame(rows,columns='name hash class available sampled'.split()).to_csv(out/'samples.csv',index=False)
    rf=fit(np.concatenate(xs),ys,seed);np.save(out/'forest.npy',rf)
    compare(rf,out)
    print('Development comparisons only. No independent accuracy.',out)
if __name__=='__main__':main()
