"""Paired step near local loss of enclosure. No connection is inserted."""
from review_context import *
def main():
    rows=[];fig,ax=plt.subplots(3,4,figsize=(14,11))
    for i,(name,pt,last) in enumerate([('C1_DsRed_0',(335,175),1.5),('C2_AF555_0',(619,474),1.5),('C2bis_AF555_0',(740,550),1.2)]):
        t=manifest[manifest.name==name].iloc[0];m=next(r for r in v.catalog().itertuples() if r.key==t.key)
        a=v.read_one(m,int(t.z));f=smooth(a,params[t.key])
        cut=core.threshold_otsu(f);sl=np.s_[t.y:t.y+1024,t.x:t.x+1024]
        x,y=pt;X,Y=t.x+x,t.y+y
        adj=[]
        if m.Z>1:
            for dz in [-1,1]:adj.append(smooth(v.read_one(m,int(t.z)+dz),params[t.key])[sl])
        for j,k in enumerate([1.,last,last+.1]):
            cc,closed=regions(f>k*cut)
            local,inside=regions(f[sl]>k*cut)
            support=f[sl]>k*cut
            if j==1:
                mask=local==local[y,x]
                assert inside[y,x]
                rim=nd.binary_dilation(mask)&support
            if j==2:
                reached=(local==local[y,x])&~support
                lost=rim&reached
                yy,xx=np.nonzero(lost)
                assert len(xx)>0
                order=np.argmin(f[sl][lost])
                xx,yy=xx[order],yy[order]
                print(name,len(np.nonzero(lost)[0]),xx,yy)
            rows.append(dict(name=name,factor=k,parent_enclosed=closed[Y,X],crop_enclosed=inside[y,x],area_um2=(local==local[y,x]).sum()*m.dx**2 if inside[y,x] else np.nan))
            rgb=np.repeat(norm(a[sl])[...,None],3,axis=-1);rgb[support]=[1,.51,.1]
            if inside[y,x]:rgb[local==local[y,x]]=[0,.55,.49]
            u=ax[i,j];u.imshow(rgb);u.plot(x,y,'+y');u.set_title(f'{name} • {k:.1f}×')
            if j==2:
                u.plot(xx,yy,'o',mfc='none',mec='cyan',ms=17)
                for l in [0,1]:ax[i,l].plot(xx,yy,'o',mfc='none',mec='cyan',ms=17)
                l,r=max(0,xx-40),min(1024,xx+41)
                d,h=max(0,yy-40),min(1024,yy+41)
                ax[i,3].imshow(a[sl][d:h,l:r],cmap='gray')
                ax[i,3].plot(xx-l,yy-d,'+',color='cyan');ax[i,3].set_title('Native • lost rim sample')
                rows[-1].update(lost_rim_px=lost.sum(),x=int(t.x+xx),y=int(t.y+yy),z=int(t.z),DN=a[sl][yy,xx],ratio=f[sl][yy,xx]/cut)
                if adj:rows[-1].update(prev_ratio=adj[0][yy,xx]/cut,next_ratio=adj[1][yy,xx]/cut)
    for u in ax.flat:u.axis('off')
    fig.tight_layout();fig.savefig(D/'breaks.png');plt.close(fig)
    pd.DataFrame(rows).to_csv(D/'breaks.csv',index=False)
    stamp(D,'breaks_done',[D/'breaks.png',D/'breaks.csv'])
if __name__=='__main__':main()
