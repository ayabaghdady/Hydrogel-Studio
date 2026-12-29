"""One-way development pathway. Nothing writes into semantic labels or the original model."""
from semantic_round2 import baseline
from active_native import *
from PIL import Image,ImageDraw
import shutil
D=root/'results/auto01'
D.mkdir(exist_ok=True)
policy=json.loads((root/'configs/auto01.json').read_text(encoding='utf-8-sig'))
def get(t):
    m=cat[t['key']];x,y,z=t['x'],t['y'],t['z']
    zs=[z] if m.Z==1 else range(z-1,z+2)
    a=np.stack([v.read_one(m,h)[y:y+1024,x:x+1024].copy() for h in zs])
    assert np.array_equal(a[len(a)//2],tifffile.imread(ML/'native'/(t['name']+'.tif')))
    return a
def pseudo(t,round_,teacher):
    name=t['name'];m=cat[t['key']];p=params[m.key]
    stack=get(t);a=stack[1];s=p['sigma']/m.dx
    with np.load(H/(name+'.npz')) as file:
        rel=file['signal'];edge=file['Sobel_barrier']|file['Canny_barrier']
        closed=file['Otsu_enclosed']|file['Watershed_enclosed']
        wall=file['Otsu_barrier']&file['Watershed_barrier']
    stable=np.ones(a.shape,bool)
    for plane in stack[::2]:
        local=smooth(plane,p)
        stable&=(local>core.threshold_otsu(local))==wall
    gap=nd.distance_transform_edt(~edge)>s
    X=predictors(a,p,1,m.peak)
    prior=np.load(O/(name+'.npz'))['context']
    q=prior if round_==1 else votes(teacher,X)
    lo,hi=np.percentile(rel,[25,75])
    mask=np.zeros(a.shape,'B');rows=[]
    for k,marg,phys in [(1,np.minimum(prior,q),closed&~wall&(rel<lo)),(2,1-np.maximum(prior,q),wall&(rel>hi))]:
        for quant in policy['fit_quantiles']:
            cut=max(.70,np.quantile(marg,quant))
            pick=phys&stable&gap&(marg>=cut)
            rows.append([name,round_,k,quant,cut,int(pick.sum()),m.dz,p['width_um']])
            if quant==policy['fit_quantiles'][0]:mask[pick]=k
    # Limit correlated samples to one per physical width square, with a hard pseudo budget.
    rng=np.random.default_rng(seed+round_);take=[]
    for k in (1,2):
        loc=rng.permutation(np.flatnonzero(mask==k))
        stride=max(1,round(p['width_um']/m.dx))
        _,i=np.unique((loc//1024//stride)*1024+(loc%1024//stride),return_index=True)
        take.extend(rng.permutation(loc[i])[:2000])
    ix=np.asarray(take,int)
    np.savez_compressed(D/f'{name}_pseudo{round_}.npz',pseudo_only=mask,sampled=ix)
    print(name,round_,np.bincount(mask.ravel()),len(ix),flush=True)
    return X.reshape(-1,len(names))[ix],mask.ravel()[ix],rows
def run():
    xs,ys=baseline()
    teacher=np.load(O/'forest.npy')
    assert np.array_equal(teacher,fit(np.concatenate(xs),ys,seed))
    table=[];samples=[]
    for r in (1,2):
        add=[];labels=[]
        for t in fields[2:]:
            x,y,rows=pseudo(t,r,teacher)
            table.extend(rows);add.append(x);labels.extend(y)
            samples.append([r,t['name'],int((y==1).sum()),int((y==2).sum())])
        pd.DataFrame(table,columns='name round class quantile cut pixels dz width'.split()).to_csv(D/'pseudo.csv',index=False)
        pd.DataFrame(samples,columns='round name interior wall'.split()).to_csv(D/'sampled.csv',index=False)
        if not len(labels):raise RuntimeError('No confident seeds')
        teacher=fit(np.concatenate(xs+add),ys+labels,seed)
        np.save(D/f'model{r}.npy',teacher)
    print('Free GiB',shutil.disk_usage(D).free/2**30)
if __name__=='__main__':run()
