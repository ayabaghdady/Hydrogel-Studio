"""Visual probes measure threshold-dependent escape, not pore labels."""
from review_context import *
def main():
    probes={'C1_DsRed_0':[(145,250),(335,175),(672,170),(490,420),(650,652)],'C2_AF555_0':[(619,474)],'C2bis_AF555_0':[(740,550)],'C3_AF555_0':[(535,500)]}
    rows=[]
    for m in v.catalog().itertuples():
        t=manifest[manifest.key==m.key].iloc[0]
        if t['name'] not in probes:continue
        name=t['name'];points=probes[name]
        a=tifffile.imread(ML/'native'/(name+'.tif'))
        cut=pd.read_csv(D/'parent.csv').set_index('name').loc[name,'cut']
        # Use the same parent response including context outside crop.
        src=v.read_one(m,int(t.z));p=params[m.key]
        f=smooth(src,p)[t.y:t.y+1024,t.x:t.x+1024]
        fig,ax=plt.subplots(1,4,figsize=(15,4))
        ax[0].imshow(norm(a),cmap='gray');ax[0].set_title('Visual samples')
        for i,(x,y) in enumerate(points,1):
            ax[0].plot(x,y,'+',color='yellow');ax[0].text(x+10,y-12,str(i),color='white')
        for step in range(4,17):
            fct=step/10
            cc,closed=regions(f>cut*fct)
            for i,(x,y) in enumerate(points,1):
                state='support' if not cc[y,x] else 'enclosed' if closed[y,x] else 'open_to_crop'
                rows.append(dict(name=name,probe=i,native_x=int(x+t.x),native_y=int(y+t.y),factor=fct,state=state))
            if step in [4,8,10]:
                u=ax[[4,8,10].index(step)+1]
                rgb=np.repeat(norm(a)[...,None],3,axis=-1)
                rgb[closed]=.5*rgb[closed]+[0,.45,.4]
                rgb[cc==0]=[1,.53,.2]
                u.imshow(rgb);u.set_title(f'{fct:.1f} × parent threshold')
                for x,y in points:u.plot(x,y,'+',color='yellow')
        for u in ax:u.axis('off')
        fig.tight_layout();fig.savefig(D/(name+'_paths.png'));plt.close(fig)
    pd.DataFrame(rows).to_csv(D/'paths_probe.csv',index=False)
    stamp(D,'paths_done',[D/'paths_probe.csv',*D.glob('*_paths.png')])
if __name__=='__main__':main()
