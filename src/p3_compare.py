"""Paired section ledger and depth diagnostics. No post-selection."""
from p3_index import *
def compare():
    plane=pd.read_csv(R/'planes.csv')
    prior=pd.read_csv(old/'planes.csv')
    keys=['key','z']
    d=plane.merge(prior,on=keys,suffixes=('','_02'),validate='one_to_one')
    assert len(d)==725 and (d.raw_sha==d.raw_sha_02).all()
    assert (d.objects_02+d.recovered-d.downgraded==d.objects).all()
    for col in ('objects','area_um2','density_mm2','occupancy_pct','open_fraction'):
        d['change_'+col]=d[col]-d[col+'_02']
    d['depth_um']=d.z*d.dz.fillna(0)
    d['native_span']=d.raw99-d.rawmed
    d['alt_material_fraction']=1-d.alt_fraction
    d.to_csv(R/'comparison.csv',index=False)
    d[d.objects_02==0].to_csv(R/'empty129.csv',index=False)
    rows=[]
    for r in d.itertuples():
        e=pd.read_csv(root/r.path/'evidence.csv')
        e=e[e.prior|e.stable].copy()
        e['key']=r.key;e['z']=r.z
        e['decision']=np.where(e.stable,np.where(e.prior,'retained','recovered'),'unresolved')
        e['area_um2']=e.pixels*r.dx*r.dy
        rows.append(e)
    q=pd.concat(rows)
    q.to_csv(R/'changes.csv',index=False)
    summary=[]
    for key,g in d.groupby('key'):
        h=q[q.key==key]
        prev=h[h.prior]
        top=prev[prev.area_um2>=prev.area_um2.quantile(.75)]
        summary.append(dict(key=key,count02=g.objects_02.sum(),count03=g.objects.sum(),recovered=g.recovered.sum(),downgraded=g.downgraded.sum(),area02=g.area_um2_02.sum(),area03=g.area_um2.sum(),prior_area_retained=prev[prev.stable].area_um2.sum()/prev.area_um2.sum(),upper_quartile_retained=top.stable.mean(),density02=g.density_mm2_02.mean(),density03=g.density_mm2.mean(),occupancy02=g.occupancy_pct_02.mean(),occupancy03=g.occupancy_pct.mean(),empty02=(g.objects_02==0).sum(),empty03=(g.objects==0).sum(),from_empty=((g.objects_02==0)&(g.objects>0)).sum()))
    result=pd.DataFrame(summary)
    print(result.round(3).to_string(index=False))
    result.to_csv(R/'summary.csv',index=False)
    fig,ax=plt.subplots(3,3,figsize=(17,10),layout='constrained')
    d['group']=np.where(d.objects_02.eq(0),'02 empty','02 nonempty')
    d['band']=np.where(d.depth_um>=100,'100+','below100')
    d[d.dz.notna()].groupby(['key','band','group']).agg(planes=('z','size'),median_span=('native_span','median'),median_open=('open_fraction_02','median'),median_threshold=('cut','median'),median_alt_material=('alt_material_fraction','median'),median_unresolved=('unresolved_02','median'),count03=('objects','sum')).to_csv(R/'depth_summary.csv')
    for j,key in enumerate(list(cat)[2:]):
        g=d[d.key==key].sort_values('z')
        for c,series in enumerate([['occupancy_pct_02','occupancy_pct'],['native_span','cut'],['open_fraction_02','alt_material_fraction']]):
            a=ax[j,c]
            for k in series:a.plot(g.depth_um,g[k],lw=1.3,label=k)
            a.scatter(g.depth_um[g.objects_02.eq(0)],np.zeros((g.objects_02==0).sum()),s=5,color='#cc2748',label='02 empty')
            if j==2:a.axvline(100,ls=':',color='gray')
            a.legend(fontsize=8);a.set_title(key);a.set_xlabel('Depth (µm)')
    fig.savefig(R/'diagnostic.png',dpi=145)
    a=pd.read_csv(R/'invariance.csv')
    b=pd.read_csv(old/'invariance.csv')
    m=a.merge(b,on=['key','tag','role','kind','z'],suffixes=('','_02'),validate='one_to_one')
    for k in ('iou_02','dice_02','bf_02','instance_f1_02'):
        m.loc[(m.ref_n_02==0)&(m.n_02==0),k]=np.nan
    m.loc[m.ref_n_02==0,['dn_02','da_02']]=np.nan
    m.to_csv(R/'stress_comparison.csv',index=False)
    common=m.dropna(subset=['iou','iou_02'])
    stats=m.groupby('key').agg(tests=('tag','size'),pass02=('passed_02','sum'),pass03=('passed','sum')).join(common.groupby('key').agg(common=('tag','size'),iou02=('iou_02','mean'),iou03=('iou','mean')))
    stats.to_csv(R/'stability.csv');print(stats)
    c=pd.read_csv(R/'critical.csv')
    c.pivot(index=['key','branch'],columns='metric',values='first_bad_input_db').to_csv(R/'crossing_db.csv')
    assert not (d.status!='provisional').any()
if __name__=='__main__':build();compare()
