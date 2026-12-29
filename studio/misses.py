from studio.backend import *
from eval_metrics import assign,overlap
from matplotlib.figure import Figure
p=OUT/'recovery'
rows=[]
fig=Figure(figsize=(13,16),layout='constrained')
for k,ax in zip(catalog(),fig.subplots(5,4)):
    for rate in [0,10]:
        d=np.load(p/f'sim{k}_{rate}.npz');a=d['truth']
        for w,method in zip(ax,['Modular','Watershed','Classical','Learned']):
            b=d[method]
            x,y,v,f=overlap(a,b);pairs=dict(assign(x,y,v,.5))
            for i in np.unique(a[a>0]):
                pix=(a==i);xy=np.argwhere(pix)
                rows.append(dict(key=k,rate=rate,method=method,target=i,matched=i in pairs,area_um2=pix.sum()*catalog()[k]['dx']**2,coverage=(b[pix]>0).mean(),best_iou=v[x==i].max(initial=0),parts=((x==i)&(f>=.1)).sum(),y=xy[:,0].mean(),x=xy[:,1].mean()))
            if rate:continue
            w.imshow(d['raw'],cmap='gray')
            for mask,col in [(np.isin(b,list(pairs.values())),'#1ccaa4'),((b>0)&~np.isin(b,list(pairs.values())),'#ff6161'),((a>0)&~np.isin(a,list(pairs)),'#ffb632')]:
                if mask.any():w.contour(mask,[.5],colors=col,linewidths=.85)
            w.set_title(k+'   '+method);w.axis('off')
fig.suptitle('Generated clean fields   /   matched teal, extra red, missed gold')
fig.savefig(p/'misses.png')
t=pd.DataFrame(rows);t.to_csv(p/'targets.csv',index=False)
print(t.query("method=='Learned' and rate==0 and not matched").to_string(index=False))
# Reinspect blind baseline rather than infer failure from Dice alone.
from studio.volume import run
from scipy import ndimage as ndi
ds=[]
for rate in (0,5,10):
    data=np.load(OUT/f'volume/C3_AF555_native/vol{rate}.npz')
    l=data['labels'];s=data['spacing']
    if not rate:ref=l
    print(rate,l.max(),np.count_nonzero(l),np.sum((l>0)&(ref>0)))
    for i in np.unique(l[l>0]):
        xyz=np.argwhere(l==i)
        ds.append(dict(rate=rate,id=i,voxels=len(xyz),clean_overlap=(ref[l==i]>0).sum(),slices=len(np.unique(xyz[:,0])),z_min=xyz[:,0].min(),z_max=xyz[:,0].max(),volume_um3=len(xyz)*np.prod(s)))
pd.DataFrame(ds).to_csv(p/'c3_trace.csv',index=False)
