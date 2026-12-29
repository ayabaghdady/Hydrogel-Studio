"""One-section gap hypotheses only. Never assign observed IDs to unknown voxels."""
from studio.targeted import *
from matplotlib.figure import Figure
k='C3_AF555';m=cat[k];p=Q/k
nodes=pd.read_csv(p/'nodes.csv');edges=pd.read_csv(p/'edges.csv')
df=pd.read_csv(T/'scan.csv')
rows=[]
fig=Figure(figsize=(15,10),layout='constrained')
axes=fig.subplots(2,3)
for z in df.nlargest(6,'gap').z:
    st=np.stack([np.load(D/k/f'in{j}.npz')['clean'] for j in range(z-1,z+2)])
    _,op,v,path,t=region(st,m,mode='raw')
    if path!='native':continue
    cc,sz,_=label(v<=t-1.4826*np.median(abs(v-np.median(v))))
    prev,mid,nxt=[archived(j) for j in range(z-1,z+2)]
    ids=[np.load(p/f'ids{j}.npy') for j in [z-1,z+1]]
    cur=blur(st[1].astype('f'),2*sampling(m)[1])
    links=np.zeros_like(mid)
    for i,sl in enumerate(ndi.find_objects(cc),1):
        if not sl:continue
        x=cc[sl]==i
        if not op[sl][x].all():continue
        pairs=[]
        for a,b in zip([prev,nxt],ids):
            h=np.bincount(a[sl][x])
            if len(h)<2 or max(h[1:])<=sz[i]/2:break
            j=1+h[1:].argmax()
            pairs.append((b[j],h[j]/(sz[i]+np.sum(a==j)-h[j])))
        if len(pairs)!=2 or min(u[1] for u in pairs)<.5:continue
        left,right=[u[0] for u in pairs]
        ends=edges[((edges.z==z)&(edges.src_track==left))|((edges.z==z+1)&(edges.dst_track==right))]
        conflict=(ends.linked|ends.split|ends['merge']).any()
        rim=core.surface(np.pad(x,1))[1:-1,1:-1]
        rise=np.median(cur[sl][rim])-np.median(cur[sl][x])
        clearance=core_distance(np.pad(x,1),m.dx).max()
        if rise<=0 or clearance<sampling(m)[2]:continue
        rows.append(dict(z=z,id=i,left=left,right=right,prev_iou=pairs[0][1],next_iou=pairs[1][1],rise=rise,branch_or_link=conflict,area=sz[i]*m.dx**2,fraction=sz[i]/mid.size))
        if not conflict:links[sl][x]=i
    np.savez_compressed(T/f'uncertain{z}.npz',candidate=links)
    if z==359:
        for ax,j,l in zip(axes[0],range(z-1,z+2),[prev,mid,nxt]):
            ax.imshow(np.load(D/k/f'in{j}.npz')['raw'],cmap='gray',vmax=1800)
            ax.contour(l>0,[.5],colors='cyan',linewidths=.6)
            if j==z:ax.contour(links>0,[.5],colors='orange',linewidths=1)
            ax.set_title(f'Z{j} observed {np.mean(l>0):.2%}');ax.axis('off')
g=pd.DataFrame(rows)
g.to_csv(T/'gaps.csv',index=False)
print(g.to_string(index=False),flush=True)
ax=axes[1,0];ax.plot(df.z,df.occ*100,label='observed');ax.plot(df.z,df.gap*100,label='majority loss');ax.legend();ax.set(xlabel='Z index',ylabel='% field')
ax=axes[1,1];a=df.query('350<=z<=368');ax.plot(a.z,a.occ*100,'o-')
for u in g.itertuples():
    if 350<=u.z<=368 and not u.branch_or_link:ax.scatter(u.z,100*(df.loc[df.z==u.z,'occ'].iloc[0]+u.fraction),color='orange',zorder=4)
ax.set(xlabel='Z index',ylabel='% field incl. hypothesis in orange')
axes[1,2].remove()
ax=fig.add_subplot(2,3,6,projection='3d')
for u in g.itertuples():
    if u.branch_or_link:continue
    pieces=[]
    for track in [u.left,u.right]:
        a=nodes[nodes.track==track].sort_values('z')
        ax.plot(a.x,a.y,a.z*m.dz,'.-')
        pieces.append(a)
    for a in [pieces[0].iloc[-1],pieces[1].iloc[0]]:
        ax.scatter(a.x,a.y,a.z*m.dz,color='orange',marker='x')
ax.set(xlabel='X µm',ylabel='Y µm',zlabel='Z µm',title='Observed paths | orange gap endpoints')
fig.suptitle('C3 • cyan observed • orange uncertain, excluded from measurements')
fig.savefig(T/'gaps.png')

