"""One full plane per channel. Separate context from changes in threshold."""
from native_panels import *
from native_fields import network
def main():
    rows=[]
    for m in cat:
        key=m.key;p=params[key]
        a,loc=field(m,1)
        full=v.read_one(m,loc['z'])
        x=loc['x'];y=loc['y'];sl=np.s_[y:y+384,x:x+384]
        assert np.array_equal(a,full[sl])
        r=apply(full,p,choices()[key])
        w=r['wall'][sl]
        with np.load(N/f'{key}_1_Otsu.npz') as z:crop=z['wall']
        c,n=nd.label(~w)
        clipped=np.isin(c,e.frame_ids(c,[0,1]))&(c>0)
        rows.append(dict(key=key,z=loc['z'],full_closed=nd.label(r['region'])[1],full_pct=100*r['region'].mean(),
            crop_wall_dice=dice(crop,w),full_accepted_in_crop_pct=100*r['region'][sl].mean(),cut_by_crop_pct=100*(clipped&r['region'][sl]).mean(),
            lateral_full_pct=100*r['accessible'].mean(),raw_crop_closed=network(w,p)['raw_closed']))
        np.savez_compressed(N/(key+'_context.npz'),wall=r['wall'],region=r['region'],accessible=r['accessible'])
        fig,ax=plt.subplots(1,3,figsize=(14,5))
        u=gray(full)
        ax[0].imshow(u,cmap='gray')
        ax[1].imshow(color(u,r))
        ax[2].imshow(color(u[sl],{k:r[k][sl] for k in ['wall','network','accessible','region']}))
        for h,title in zip(ax,['Native plane','Full plane support','A in full context']):
            h.set_title(title);h.axis('off')
        for h in ax[:2]:h.add_patch(plt.Rectangle((x,y),383,383,fill=False,color='white',lw=2))
        fig.suptitle(key+'   Z '+str(loc['z'])+'    Otsu • green candidates, purple accessible')
        save(fig,key+'_context')
        write('context',rows);print(rows[-1])
    mark('context_done',[N/'context.csv',*N.glob('*_context.*')])
if __name__=='__main__':main()
