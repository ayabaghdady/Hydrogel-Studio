from studio.final_verify import *
from studio.associate import Q
from matplotlib.figure import Figure
def aggregate():
    t=pd.read_csv(OUT/'targeted_review/metrics.csv').query("method=='Modular'").copy()
    for col,val in dict(precision=t.tp/t['count'],recall=t.tp/t.ref_count,f1=2*t.tp/(t['count']+t.ref_count),dice=2*t.iou/(1+t.iou),err_count=abs(t['count']-t.ref_count)/t.ref_count.replace(0,np.nan),err_density=t.err_count,err_occupancy=t.err_total_area).items():
        assert np.allclose(t[col],val,equal_nan=True),col
    for name in ['mean_a','mean_b','mean_perimeter','total_area']:
        ref=t['ref_'+name]
        assert np.allclose((t[name]-ref).abs()/ref.replace(0,np.nan),t['err_'+name],equal_nan=True)
    t['ref_px']=t.ref_total_area/t.dx**2
    t['pred_px']=t.total_area/t.dx**2
    t['intersection']=((t.ref_px+t.pred_px)*t.dice.fillna(0)/2).round()
    t.to_csv(V/'per_image.csv',index=False)
    rows=[]
    for (native,mode,rate),g in t.groupby(['native','mode','rate']):
        a,b,c=g[['tp','fp','fn']].sum();n=g.ref_count.sum();p=g['count'].sum()
        s=g.intersection.sum();u=g.ref_px.sum()+g.pred_px.sum()
        rec=dict(native=native,mode=mode,rate=rate,n_fields=len(g),tp=a,fp=b,fn=c,pooled_precision=a/p,pooled_recall=a/n,pooled_f1=2*a/(p+n),pooled_count_error=abs(p-n)/n,pooled_pixel_iou=s/(u-s),pooled_pixel_dice=2*s/u)
        for k in ['precision','recall','f1','iou','dice','boundary_f1','err_count','err_density','err_total_area','err_occupancy','err_mean_perimeter','err_mean_a','err_mean_b']:
            rec['macro_'+k]=g[k].mean();rec['defined_'+k]=g[k].count()
        rows.append(rec)
    df=pd.DataFrame(rows);df.to_csv(V/'aggregates.csv',index=False)
    print(df.query("native==False and mode=='auto' and rate==0").T.to_string())
    print(df.query('native==False')[['mode','rate','pooled_f1','macro_iou']])
    tr=pd.read_csv(ROOT/'results/modular_audit/transforms.csv')
    print(tr.groupby('kind')[['iou','f1']].agg(['mean','count']))
def tracks():
    k='C3_AF555';m=cat[k];p=Q/k
    n=pd.read_csv(p/'nodes.csv');e=pd.read_csv(p/'edges.csv')
    f=pd.read_csv(p/'tracks.csv')
    a=n.set_index(['z','id'])
    u=a.loc[list(zip(e.z-1,e.src))].reset_index();v=a.loc[list(zip(e.z,e.dst))].reset_index()
    shift=np.hypot(u.x-v.x,u.y-v.y)
    assert np.allclose(shift,e.shift_um) and np.allclose(np.hypot(shift,m.dz),e.distance_um)
    assert np.array_equal(e.split,e.duplicated(['z','src'],keep=False)) and np.array_equal(e['merge'],e.duplicated(['z','dst'],keep=False))
    ok=~(e.split|e['merge'])&(e.overlap>=.5)&(e.area_ratio>=.5)&(e.aspect_ratio>=.5)&(shift<=np.sqrt(np.minimum(u.area,v.area)/np.pi)+m.dz)
    assert np.array_equal(ok,e.linked) and np.array_equal(ok,u.track==v.track)
    assert (f['last']-f['first']+1==f.samples).all()
    g=f[f.samples==1].copy()
    def touches(t):return g.track.isin(set(t.src_track)|set(t.dst_track))
    g['status']=np.select([touches(e[e.split|e['merge']]),touches(e),g['first'].isin([0,m.Z-1])],['branch/merge','failed continuation','stack endpoint'],default='no recorded overlap')
    g.to_csv(V/'singleton.csv',index=False)
    print(g.status.value_counts(),len(e),sum(ok))
def planar():
    rows=[];fig=Figure(figsize=(14,5),layout='constrained')
    for ax,(k,i) in zip(fig.subplots(1,3),[('C1_DsRed',219),('C1_DsRed',221),('C1_Bright',577)]):
        m=cat[k];dx,s,r=sampling(m)
        l=np.load(Q/f'final_{k}.npz')['Combined' if k=='C1_DsRed' else 'Modular']
        raw=np.load(D/k/'in0.npz')['raw']
        v=blur(raw.astype('f'),s)*(-1 if k=='C1_Bright' else 1)
        pad=round(r/dx);v-=blur(v,4*pad)
        yy,xx=np.where(l==i)
        sl=np.s_[max(0,yy.min()-3*pad):yy.max()+3*pad,max(0,xx.min()-3*pad):xx.max()+3*pad]
        x=l[sl]==i;z=v[sl]
        dist=nd.distance_transform_edt(~x)-nd.distance_transform_edt(x)
        dy,dd= np.gradient(blur(dist.astype('f'),s))
        y,b=np.where(core.surface(x));norm=np.maximum(.01,np.hypot(dy[y,b],dd[y,b]))
        h=np.arange(-pad,pad+1)[:,None]
        w=nd.map_coordinates(z,[y+h*dy[y,b]/norm,b+h*dd[y,b]/norm],order=1,mode='nearest')
        evidence=w[-1]>w[0];offset=np.argmax(np.diff(w,axis=0),axis=0)-pad+.5
        rows.append(dict(key=k,id=i,positive=evidence.mean(),median_offset_um=np.median(offset[evidence])*dx,within_sigma=(abs(offset[evidence])<=s).mean()))
        ax.imshow(raw[sl],cmap='gray',vmin=np.percentile(raw,1),vmax=np.percentile(raw,99.7))
        ax.scatter(b,y,c=np.where(evidence,'cyan','red'),s=1)
        ax.axis('off');ax.set_title(f'{k} {i} | {evidence.mean():.1%} positive')
    fig.suptitle('Local wall response across contour normals | cyan positive, red unsupported')
    fig.savefig(V/'walls.png')
    print(pd.DataFrame(rows));pd.DataFrame(rows).to_csv(V/'walls.csv',index=False)
if __name__=='__main__':aggregate();tracks();planar()
