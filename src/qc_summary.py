"""Join QC tables, retain undefined cases and audit matched fields."""
from qc_native import *
def joined(glob):
    return pd.concat([pd.read_csv(x) for x in sorted(Q.glob(glob)) if x.stat().st_size>8],ignore_index=True)
def stats(d,by,cols,name):
    g=d.groupby(by)[cols].agg(['count','mean','std','min','max'])
    g.columns=['_'.join(q) for q in g.columns]
    write(g.reset_index(),Q/name)

def config1():
    """Revisit P95 8-connected excursions in the exact original V3 fields."""
    prof=pd.read_csv(v.OUT/'preprocessing/tiles.csv')
    rows=[]
    for m in v.catalog().itertuples():
        if m.Z!=1:continue
        tile=prof[prof.key==m.key].iloc[0]
        a=v.read_one(m,0)[tile.y:tile.y+tile.h,tile.x:tile.x+tile.w].astype('f')
        for label in ('raw','bilateral'):
            sig=tile.sigma1_um/m.dx
            k=max(3,2*round((np.sqrt(12*sig**2+1)-1)/2)+1)
            b=a if label=='raw' else cv2.bilateralFilter(a/m.peak,k,2*tile.noise_scale_dn/m.peak,sig,borderType=cv2.BORDER_REFLECT)*m.peak
            for name,t in [('rank',np.percentile(b,95)),('fixed_native',np.percentile(a,95))]:
                cc,n=nd.label(b>t,np.ones((3,3)))
                area=np.bincount(cc.ravel())[1:]
                rows.append(dict(key=m.key,mode=label,threshold=name,cut=t,n=n,singletons=(area==1).sum(),
                    two_to_four=((area>1)&(area<=4)).sum(),five_plus=(area>=5).sum(),
                    largest_px=area.max(),bright_area=(b>t).sum()))
    write(pd.DataFrame(rows),Q/'C1_components.csv')

def aggregate():
    config1()
    a=joined('*/*/native.csv')
    assert len(a)==960
    write(a,Q/'native.csv')
    fits=joined('*/*/fits.csv')
    write(fits,Q/'ellipses.csv')
    cal=joined('*/calibration.csv')
    write(cal,Q/'calibration.csv')
    ev=a[a.split!='cal'].copy()
    b=ev[ev.case=='bilateral']
    ref=b.set_index(['method','key','split'])
    fields=['count','area_px2','network_cc','connected','occupancy_pct','barrier_cc','wall_pct']
    dif=ev.merge(ref[fields].add_prefix('ref_'),on=['method','key','split'])
    for k in fields:
        dif['delta_'+k]=dif[k]-dif['ref_'+k]
        dif['change_pct_'+k]=100*dif['delta_'+k]/dif['ref_'+k].replace(0,np.nan)
    dif['status']=np.select([(dif.ref_count==0)&(dif['count']==0),dif.ref_count==0,dif['count']==0,
         (dif.change_pct_area_px2.abs()>10)|(dif.change_pct_count.abs()>10)],
         ['both_empty','appearance','loss','over10'],default='within10')
    write(dif,Q/'sensitivity.csv')
    stats(ev[ev.case.isin(C['filters'])],['key','method','case'],fields+['density_mm2','wall_dice','region_dice'],'native_stats.csv')
    stats(dif,['key','method','case'],['delta_'+k for k in fields],'sensitivity_stats.csv')
    s2=pd.read_csv(Q/'synthetic2.csv')
    s3=joined('*/synthetic3.csv');z=joined('*/native3.csv')
    assert len(s3)==72 and len(z)==78
    write(z,Q/'native3.csv');write(s3,Q/'synthetic3.csv')
    scoreset=['precision','recall','dice','iou','boundary_precision','boundary_recall','boundary_f1','hd95_um','instance_f1','pq',
        'size_bias_pct','missed','false_ids','merges','splits']
    stats(s2,['method','mode'],scoreset,'synthetic2_stats.csv')
    stats(s3,['key','method'],scoreset,'synthetic3_stats.csv')
    stats(z,['key','method','case'],['wall_pct','closed_um3','partial_um3','network_cc'],'native3_stats.csv')
    noise=pd.read_csv(Q/'impulse.csv')
    stats(noise[noise.rate>0],['reference','key','method','kind','rate'],['input_psnr','wall_stability','region_stability',
        'error_count','error_area_px2','error_theory_px2'],'impulse_stats.csv')
    eq=pd.read_csv(Q/'equivariance.csv')
    stats(eq,['method','transform'],['wall_equivariance','region_equivariance','area_ratio','count_change'],'equivariance_stats.csv')
    old=pd.concat([pd.read_csv(x) for x in sorted((Q.parent/'qc_v1').glob('*/*/native.csv'))])
    diff=a.merge(old,on=['key','split','case','method','sha'],suffixes=('','_old'))
    assert len(diff)==len(a)
    write(diff[['key','split','method','case','count','count_old','area_px2','area_px2_old','network_cc','network_cc_old']],Q/'bin_correction.csv')
    print('bin effect',sum(diff['count']!=diff.count_old),sum(diff.area_px2!=diff.area_px2_old))
    print(pd.read_csv(Q/'C1_components.csv').to_string(index=False))
    print(dif[dif.case.isin(['low','high'])].groupby(['key','status']).size().unstack())
    print(b[['key','split','method','count','occupancy_pct']].round(2).to_string(index=False))
    print(s3.groupby(['key','method']).dice.agg(['mean','std','min']))
    print(s2.groupby('mode').dice.agg(['mean','std','min']))
    print(pd.read_csv(Q/'critical.csv').query("metric=='error_area_px2'").groupby(['reference','status']).size())
if __name__=='__main__':aggregate()

