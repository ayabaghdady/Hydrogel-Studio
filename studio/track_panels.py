"""Shared XYZ crosshair and persistent track colors on the original sampling grid."""
from studio.associate import *
from matplotlib.figure import Figure
def panel(k):
    p=Q/k;m=cat[k]
    nodes=pd.read_csv(p/'nodes.csv');tracks=pd.read_csv(p/'tracks.csv')
    chosen=tracks.sort_values(['samples','mean_area']).iloc[-1].track
    seq=nodes[nodes.track==chosen]
    row=seq.iloc[len(seq)//2]
    x,y,z=round(row.x/m.dx),round(row.y/m.dy),int(row.z)
    a=np.load(p/'preview.npy',mmap_mode='r')
    # Take both orthogonal slices at exactly the selected native pixel.
    planes=[]
    for j in range(m.Z):
        with np.load(paths(k)/f'section{j}.npz') as f:
            from studio.production import unpack
            l=unpack(f,'instances');v=unpack(f,'state')
            lut=np.load(p/f'ids{j}.npy')
            lines=np.stack([l[y],l[:,x]]);states=np.stack([v[y],v[:,x]])
            planes.append(lut[np.where(states==1,lines,0)])
            if j==z:xy=lut[np.where(v==1,l,0)]
    planes=np.stack(planes)
    cols=np.random.default_rng(42).uniform(.24,1,(int(tracks.track.max())+1,3))
    cols[0]=[.04,.07,.11];cols[int(chosen)]=[1,.74,.1]
    fig=Figure(figsize=(15,10),layout='constrained');grid=fig.add_gridspec(3,2,height_ratios=[2,1,1])
    ax=fig.add_subplot(grid[:,0]);ax.imshow(cols[xy],extent=(0,m.X*m.dx,m.Y*m.dy,0))
    for r in nodes[nodes.z==z].itertuples():ax.text(r.x,r.y,str(r.track),ha='center',color='white',fontsize=8,bbox=dict(facecolor='black',alpha=.4,pad=.5))
    ax.set(title=f'XY   Z{z}   ·   track IDs',xlabel='X (µm)',ylabel='Y (µm)')
    ax.axvline(x*m.dx,color='white',alpha=.45);ax.axhline(y*m.dy,color='white',alpha=.45)
    for i,name in enumerate(['X','Y']):
        ax=fig.add_subplot(grid[i+1,1]);ax.imshow(cols[planes[:,i]],extent=(0,m.X*m.dx,m.Z*m.dz,0),interpolation='nearest')
        ax.axhline(z*m.dz,color='white',lw=.8);ax.axvline([x,y][i]*m.dx,color='white',lw=.8)
        ax.set(xlabel=name+' (µm)',ylabel='Z (µm)')
    ax=fig.add_subplot(grid[0,1],projection='3d')
    for t,b in nodes.groupby('track'):
        if len(b)<2:continue
        ax.plot(b.x,b.y,b.z*m.dz,color=cols[t],lw=2 if t==chosen else 1)
    ax.set_box_aspect((m.X*m.dx,m.Y*m.dy,m.Z*m.dz))
    ax.set(title='Observed centroid paths · multi-section only',xlabel='X µm',ylabel='Y µm',zlabel='Z µm',xlim=(0,m.X*m.dx),ylim=(0,m.Y*m.dy),zlim=(0,m.Z*m.dz))
    fig.suptitle(f'{k}   |   Track {int(chosen)} in gold   |   Sections linked by overlap, not confirmed individual pores')
    fig.savefig(p/'linked.png',dpi=120)
    edges=pd.read_csv(p/'edges.csv')
    return dict(key=k,tracks=len(tracks),multi=(tracks.samples>1).sum(),max_samples=tracks.samples.max(),singles=(tracks.samples==1).sum(),links=edges.linked.sum(),split_events=len(edges[edges.split].drop_duplicates(['z','src'])),merge_events=len(edges[edges['merge']].drop_duplicates(['z','dst'])),face_nodes=(nodes.state==3).sum(),nodes=len(nodes))
if __name__=='__main__':
    rows=[panel(k) for k in list(cat)[2:]]
    pd.DataFrame(rows).to_csv(Q/'tracks.csv',index=False)
    print(rows)
