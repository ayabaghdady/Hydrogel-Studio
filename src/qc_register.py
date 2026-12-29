"""Parameter provenance, calibration and principal physical results."""
from qc_summary import *
def register():
    a=pd.read_csv(Q/'calibration.csv')
    d=pd.read_csv(Q/'sensitivity.csv')
    rows=[]
    for p in a.itertuples():
        t=d[d.key==p.key]
        def add(name,val,unit,basis,variants='',status='provisional'):
            g=t[t.case.isin(variants.split())]
            rows.append(dict(key=p.key,channel=p.channel,dx_um=p.dx,dz_um=p.dz,bits=p.bits,
              cal_z=p.z,p10=p.p10,p995=p.p995,noise_dn=p.noise,parameter=name,value=val,unit=unit,basis=basis,
              comparisons=variants,trial_count=len(g),max_abs_delta_occupancy_pp=g.delta_occupancy_pct.abs().max(),
              max_abs_count_change=g.delta_count.abs().max(),max_abs_net_cc_change=g.delta_network_cc.abs().max(),status=status))
        add('detector_limit',p.peak,'DN','embedded component depth checked with native range',status='verified metadata')
        add('XY',p.dx,'um/px','XML and directory guard',status='verified nominal sampling')
        if pd.notna(p.dz):
            add('Z',p.dz,'um/plane','XML nominal step',status='verified nominal sampling')
            add('sigma_z',p.sigma/p.dz,'planes','same physical sigma as XY; compare grids in physical_synthetic3.csv')
            add('transverse side tap',.25*(p.dx/p.dz)**2,'weight','match XY variance; compare stencil_effect.csv','')
            add('Z links','face','adjacency','26-link sensitivity in physical_native3.csv')
        add('profile width',p.width_um,'um',f'{p.n_peaks} peaks on calibration rows; not wall thickness',status='measured proxy')
        add('sigma',p.sigma,'um','max(width/6, dx/sqrt(2)); Gaussian and derivative smoothing','narrow broad')
        add('median and bilateral diameter',p.k,'px','nearest odd box variance diameter, min 3; candidate bundle comparison','raw median gaussian')
        add('bilateral range',2*p.noise,'DN','twice calibration diagonal MAD scale; candidate-level sensitivity only','raw median gaussian')
        add('CLAHE','2 / 4x4','clip / tiles','earlier Phase 1 candidate; compared on/off','bilateral_CLAHE')
        add('log noise scale',3*p.noise,'DN','test weak-signal recovery against linear input','linear')
        add('signal polarity','positive','contrast','compare inverse without claiming label specificity','inverse')
        add('floor grid',4,'tiles per side','pooled P10 field; illumination sensitivity','grid2')
        add('cuts','native.csv','corrected signal and gradient/um','1024-bin Otsu right edge per field, ±5% perturbation','low high grad_low grad_high')
        add('low intensity multiplier',.45,'ratio','prior pilot baseline; grow weaker signal','floor40 floor50')
        add('Canny low multiplier',.4,'ratio','prior pilot, compare .35 and .45','ratio35 ratio45')
        add('minimum radius',p.width_um,'um','one observed profile width, compare half','radius_half')
        add('automatic gap repair',0,'um','disable to protect connected space; historical repair tests in phase2_v3/comparison/followup.csv',status='safeguard')
        add('Watershed prominence',p.sigma,'um','one sigma baseline; 1,3,6,12 sigma sweep on different fields in phase2_v3 Watershed prominence.csv')
        add('marker footprint radius',max(2*p.sigma,p.dx),'um','pilot local maximum radius; not independently tuned')
        add('upper clip',99.95,'percentile','hot-tail control; actual effect not isolated')
        add('profile protocol','16 / 3 / 2','px stride / noise multiple / min width px','Phase 1 estimator; not independently tuned')
        add('boundary tolerance',1,'um','pilot comparison convention; exceeds some lateral pixels, smaller than coarse Z step',status='evaluation convention')
        add('instance match',.5,'IoU strictly above','unique matching for disjoint objects',status='evaluation convention')
    write(pd.DataFrame(rows),Q/'parameters.csv')
    for key in ['synthetic3','native3']:
        old=pd.read_csv(Q/(key+'.csv'))
        g=joined('physical/*/'+key+'.csv')
        assert len(old)==len(g)
        cols=['key','method','shape','ref','input_hash'] if key=='synthetic3' else ['key','method','case','split','sha']
        assert len(old.merge(g,on=cols))==len(g)
        write(g,Q/('physical_'+key+'.csv'))
        metrics=['dice','boundary_f1','hd95_um','instance_f1','size_bias_pct','false_ids','missed','splits','merges'] if key=='synthetic3' else ['wall_pct','closed_um3','partial_um3','network_cc']
        stats(g,['key','method']+([] if key=='synthetic3' else ['case']),metrics,'physical_'+key+'_stats.csv')
        if key=='synthetic3':
            print(g.groupby(['key','method']).dice.agg(['mean','std','min']))
        else:
            t=old.merge(g,on=cols,suffixes=('_index','_physical'))
            t['delta_pp']=t.wall_pct_physical-t.wall_pct_index
            write(t,Q/'stencil_effect.csv')
            print(t.groupby('key').delta_pp.agg(['min','max']))
if __name__=='__main__':register()

