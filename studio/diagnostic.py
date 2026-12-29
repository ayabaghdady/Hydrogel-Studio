from studio.backend import *
from matplotlib.figure import Figure
p=OUT/'recovery'
fig=Figure(figsize=(12,8),layout='constrained')
axes=fig.subplots(2,3)
for ax,k in zip(axes,['C1_DsRed','C2_AF555']):
    a=np.load(p/f'field{k}_0.npz')
    new=(a['Learned']>0)&(a['Modular']==0)
    cc,n=nd.label(new)
    boxes=nd.find_objects(cc);i=np.bincount(cc.ravel())[1:].argmax()
    y,x=boxes[i];j=max(0,(y.start+y.stop)//2-190);u=max(0,(x.start+x.stop)//2-190)
    tile=np.s_[j:j+380,u:u+380]
    raw=a['raw'][tile]
    print(k,u,j,(cc==i+1).sum())
    for w,key in zip(ax,['raw','Modular','Learned']):
        w.imshow(raw,cmap='gray',vmin=np.percentile(raw,1),vmax=np.percentile(raw,99))
        if key!='raw':w.contour(a[key][tile]>0,[.5],colors='#36e7cf',linewidths=1)
        if key=='Learned':w.contour(new[tile],[.5],colors='#ffc352',linewidths=1.5)
        w.set_title(f'{k}   {key}');w.axis('off')
    from PIL import Image
    Image.fromarray(raw).save(p/'blinded'/('B7.tif' if k=='C1_DsRed' else 'B8.tif'))
fig.suptitle('Additional candidates in amber   /   unconfirmed, selected using model disagreement')
fig.savefig(p/'details.png')
fig=Figure(figsize=(11,6),layout='constrained')
for col,rate in zip(fig.subplots(2,3).T,[0,5,10]):
    d=np.load(OUT/f'volume/C3_AF555_native/vol{rate}.npz')
    for ax,z in zip(col,[4,12]):
        ax.imshow(d['raw'][z],cmap='gray',vmin=0,vmax=11000)
        ax.contour(d['labels'][z]>0,[.5],colors='orange',linewidths=1.2)
        ax.contour(d['open'][z],[.5],colors='cyan',linewidths=.45)
        ax.set_title(f'Z{209+z}   •   {rate}%');ax.axis('off')
fig.suptitle('C3 original blind filter   /   eligible orange, frame-connected cyan')
fig.savefig(p/'trace.png')
