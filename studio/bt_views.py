"""Visual diagnostics cropped around actual failures."""
from studio.bt_probe import *
from matplotlib.figure import Figure
def draw():
    fig=Figure(figsize=(14,11),layout='constrained')
    for axrow,k,z in zip(fig.subplots(2,3),['C2_AF555','C2bis_AF555'],[163,26]):
        raw=stack(cat[k],z)[1];a=raw[768:1280,768:1280]
        for ax,kind,img in zip(axrow,['original','reflected','real_context'],[a,np.pad(a,((9,0),(13,0)),mode='reflect')[:-9,:-13],raw[759:1271,755:1267]]):
            q=np.load(B/f'{k}_{z}_{kind}.npz');l=q['labels']
            ax.imshow(display_img(img),cmap='gray')
            ax.contour(l>0,[.5],colors='cyan',linewidths=1)
            if kind!='original':
                ax.axhline(9,color='orange');ax.axvline(13,color='orange')
            for i,sl in enumerate(ndi.find_objects(l),1):
                if sl:ax.text(sl[1].start,sl[0].start,str(i),color='yellow')
            ax.set_title(f'{k} Z{z} | {kind}')
    fig.savefig(B/'translation.png')
    fig=Figure(figsize=(15,12),layout='constrained')
    for axrow,(k,z,rate) in zip(fig.subplots(4,3),[('C2_AF555',52,0),('C3_AF555',140,0),('C3_AF555',217,5),('C3_AF555',299,5)]):
        p=M/f'{k}_{z}';raw=np.load(D/k/f'in{z}.npz')['raw']
        d=np.load(p/'labels0.npz');l=d['measured'];a=d['region']
        if not rate:
            table=pd.read_csv(B/'parents.csv')
            u=table[(table.key==k)&(table.z==z)&(table.rate==0)].sort_values(['n','markers'],ascending=False).iloc[0]
            y,x=np.where(a==u.parent);y=int(np.mean(y));x=int(np.mean(x))
            trial=np.load(B/f'{k}_{z}_test.npz')['labels']
            title='Support trial'
        else:
            e=pd.read_csv(B/'events.csv');q=e[(e.z==z)&(e.rate==rate)].iloc[0]
            y,x=int(q.y),int(q.x);trial=np.load(p/f'labels{rate}.npz')['measured'];title='5% Modular'
        pad=215 if not rate else 65
        sl=np.s_[max(0,y-pad):y+pad,max(0,x-pad):x+pad]
        for ax,b,name in zip(axrow,[None,l,trial],['original','Modular',title]):
            ax.imshow(display_img(raw)[sl],cmap='gray')
            if b is not None:
                ax.contour(find_boundaries(b[sl]),[.5],colors='cyan',linewidths=.55)
                if name=='Modular':
                    yy,xx=np.where(d['markers'][sl]>0);ax.scatter(xx,yy,s=9,c='orange')
            ax.set_title(f'{k} Z{z} | {name}');ax.axis('off')
    fig.savefig(B/'failures.png')
    fig=Figure(figsize=(14,8),layout='constrained')
    for axrow,seed in zip(fig.subplots(3,3),[0,202000,202001]):
        u=np.load(B/f'slab_{seed}_2.npz')['component']
        raw=stack(cat['C3_AF555'],359,2)
        for ax,n in zip(axrow[:2],[3,2]):
            ax.imshow(cv2.imread(str(B/f'slab_{seed}_{n}.png'))[:,:,::-1]);ax.axis('off');ax.set_title(f'Seed {seed} | {n} robust scales')
        yy,xx=np.where(u[2]);y=int(np.median(yy));x=np.flatnonzero(u[2,y])[-1]
        ax=axrow[2];sl=np.s_[:,y,x-24:x+24]
        ax.imshow(raw[sl],cmap='gray',vmax=1800,interpolation='nearest')
        ax.contour(u[sl],[.5],colors='orange');ax.set_aspect(cat['C3_AF555'].dz/cat['C3_AF555'].dx)
        ax.set_title(f'XZ right wall at Y {y} | original + trial');ax.set_ylabel('plane');ax.set_xlabel('native X sample')
    fig.savefig(B/'wall_xz.png')
if __name__=='__main__':draw()
