"""Independent PSNR and noise failure checks on the same full native fields."""
from p3_tests import *
from p3_full import loc
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
def run():
    data=pd.read_csv(R/'impulses.csv')
    prior=pd.read_csv(old/'impulses.csv').query("method=='Persistent'")
    keys=['key','branch','rate']
    both=data.merge(prior,on=keys,suffixes=('','_02'),validate='one_to_one')
    assert len(both)==60
    np.testing.assert_allclose(both.psnr_input,both.psnr_input_02)
    np.testing.assert_allclose(both.psnr_processed,both.psnr_processed_02)
    for k in [x[4:] for x in data if x.startswith('err_')]:
        ref=data['clean_'+k]
        actual=data[k]
        np.testing.assert_allclose((actual-ref).abs()/ref.abs().replace(0,np.nan),data['err_'+k],atol=1e-10,equal_nan=True)
    both.to_csv(R/'noise_comparison.csv',index=False)
    fig,ax=plt.subplots(5,3,figsize=(14,16),layout='constrained')
    checks=[];fail=[];positions=[]
    for j,t in enumerate(fields):
        k=t['key'];m=cat[k];st=stack(m,t['z']);mid=len(st)//2
        assert st.max()<=m.peak
        g=both[both.key==k]
        for col,metric in enumerate(['iou','err_count','err_total_area']):
            a=ax[j,col]
            for branch,color in [('unfiltered','#c85328'),('median3','#156f89')]:
                q=g[g.branch==branch].sort_values('rate')
                for ext,style in [('_02','--'),('','-')]:
                    a.plot(q.psnr_input,q[metric+ext],style,color=color,marker='o',ms=3,label=branch+' '+('02' if ext else '03'))
            if col:a.axhline(.1,color='gray',ls=':');a.set_yscale('symlog',linthresh=.1)
            a.set_title(k+'   '+metric);a.invert_xaxis();a.grid(alpha=.22);a.set_xlabel('Input PSNR (dB)')
        p=R/(k+'_full_pairs.csv')
        if p.stat().st_size>4:
            pairs=pd.read_csv(p)
            d=signal(st,m)
            base=summary(d['labels']*d['body'],m.dx)[1]
            pairs=pairs.merge(base[['id','area']],left_on='clean_id',right_on='id')
            pairs['center_radii']=pairs.center_shift_um/np.sqrt(pairs.area/np.pi)
            positions.append(pairs)
        for rate in plan['rates']:
            noisy=corrupt(st,m,rate)
            for name,a in [('unfiltered',noisy),('median3',median(noisy))]:
                q=g[(g.rate==rate)&(g.branch==name)].iloc[0]
                rmse=cv2.norm(st[mid],a[mid],cv2.NORM_L2)/np.sqrt(st[mid].size)
                direct=20*np.log10(float(m.peak)/rmse)
                assert abs(direct-q.psnr_processed)<1e-7
                checks.append(dict(key=k,rate=rate,branch=name,peak=m.peak,minimum=st.min(),maximum=st.max(),psnr=direct,delta_db=direct-q.psnr_processed))
                # Inspect first severe overlap loss in each branch.
                if q.iou<.5 and not any(x['key']==k and x['branch']==name for x in fail):
                    for mode,inp in [('clean',st),('perturbed',a)]:
                        d=signal(inp,m);e=d['ev']
                        fail.append(dict(key=k,branch=name,rate=rate,mode=mode,iou=q.iou,threshold=d['cut'],open_fraction=d['opened'].mean(),primary_persistent=e.prior.sum(),supported=e.supported.sum(),qualified=d['n'],occupancy=d['area']))
        if k=='C3_AF555':
            inspect=[]
            no=corrupt(st,m,1)
            for tag,b in [('clean',st),('impulse1',no),('median1',median(no))]:
                d=signal(b,m)
                tab=summary(d['labels']*d['body'],m.dx)[1]
                tab['mode']=tag
                inspect.append(tab)
            pd.concat(inspect).to_csv(R/'c3_perimeter.csv',index=False)
        for kind,b,_,s in stress(st,m):
            if kind in ('rot90','translate','scale'):
                x,y=align(st[mid],b[len(b)//2],kind)
                if kind!='scale':assert np.array_equal(x,y)
                else:print(k,'roundtrip scale MAE counts',np.abs(x.astype(float)-y).mean())
    ax[0,0].legend(fontsize=8);fig.savefig(R/'errors.png',dpi=135)
    pd.DataFrame(checks).to_csv(R/'psnr_verification.csv',index=False)
    pd.DataFrame(fail).to_csv(R/'collapse.csv',index=False)
    pd.concat(positions).to_csv(R/'matched.csv',index=False)
    print(both.groupby('key')[['iou_02','iou']].mean())
    blank=np.zeros((20,20),np.int32)
    assert np.isnan(masks(blank,blank,1.,1.)[0]['iou'])
    assert np.isnan(summary(blank,1.)[0]['mean_area'])
if __name__=='__main__':run()
