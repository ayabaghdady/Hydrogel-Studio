from studio.backend import *
from PIL import Image
from matplotlib.figure import Figure
p=OUT/'recovery'
rows=[]
for k,m in catalog().items():
    for rate in (0,10):
        d=np.load(p/f'field{k}_{rate}.npz');b=d['Modular'];h=d['Learned'];c=d['Classical']
        assert np.array_equal(h[b>0],b[b>0]) and np.array_equal(c[b>0],b[b>0])
        assert np.array_equal(h[c>0],c[c>0])
        for i in np.setdiff1d(h,b):
            y,x=np.where(h==i)
            rows.append(dict(key=k,rate=rate,id=i,source='classical' if (c[y,x]>0).any() else 'learned',area_um2=len(x)*m['dx']**2,x=x.mean(),y=y.mean()))
t=pd.DataFrame(rows);t.to_csv(p/'additions.csv',index=False)
f=t.query("key=='C3_AF555' and rate==0").sort_values('area_um2')
d=np.load(p/'fieldC3_AF555_0.npz');a=d['raw'];l=d['Learned']
fig=Figure(figsize=(10,13),layout='constrained')
for n,(ax,r) in enumerate(zip(fig.subplots(4,3).flat,f.itertuples())):
    j=min(1856,max(0,int(r.y)-96));i=min(1856,max(0,int(r.x)-96));sl=np.s_[j:j+192,i:i+192]
    raw=a[sl]
    ax.imshow(raw,cmap='gray',vmin=0,vmax=max(1,np.percentile(raw,99.5)))
    ax.contour(l[sl]==r.id,[.5],colors='#ffcb6e',linewidths=.8)
    ax.set_title(f'ID {r.id}   {r.area_um2:.2f} µm²');ax.axis('off')
    if n in [0,5,11]:Image.fromarray(raw).save(p/'blinded'/('B'+str({0:9,5:10,11:11}[n])+'.tif'))
fig.suptitle('C3 Z181 additional sections in area order • 192 px windows • unverified')
fig.savefig(p/'C3_additions.png')
print(f[['id','area_um2']]);print('All previous measured IDs and pixels preserved')
