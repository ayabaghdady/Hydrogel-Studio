from studio.bt_probe import *
from matplotlib.figure import Figure
def summary(kind):
    paths=sorted(B.glob(f'{kind}_*/scores.csv'))
    assert len(paths)==dict(regression=30,fresh=15,native=5)[kind],len(paths)
    t=pd.concat([pd.read_csv(x) for x in paths],ignore_index=True)
    by=['key','scene','mode','rate','rep']
    assert not t.duplicated(by+['method']).any()
    assert t.groupby(by)['hash'].nunique().eq(1).all()
    assert t.groupby(['key','scene','method','mode']).size().eq(13).all()
    assert len(t)==len(paths)*26*2.4
    if kind!='fresh':
        before=pd.read_csv(A/'per_image.csv')
        r=t[t.method=='Modular'].merge(before,on=by,suffixes=['','_old'],validate='one_to_one')
        assert len(r)==len(paths)*26 and (r['hash']==r.hash_old).all()
        bad=np.zeros(len(r),bool)
        for col in ['tp','fp','fn','iou','boundary_f1','err_count','err_mean_a','err_mean_b','err_mean_perimeter']:
            bad|=~np.isclose(r[col],r[col+'_old'],equal_nan=True)
        r[bad].to_csv(B/f'{kind}_rerun_differences.csv',index=False)
        print(kind,'rerun discrepancies',bad.sum())
    t.to_csv(B/f'{kind}_per_image.csv',index=False)
    cols=['err_count','err_total_area','err_mean_area','err_occupancy','err_density','err_mean_perimeter','err_mean_a','err_mean_b','err_mean_ellipse']
    rows=[];cross=[]
    for ix,d in t.groupby(['key','method','rate','mode']):
        rec=dict(zip(['key','method','rate','mode'],ix))
        a,b,c=d[['tp','fp','fn']].sum();s=d.intersection.sum();u=d.union.sum()
        ratio0=lambda a,b:a/b if b else np.nan
        rec.update(tp=a,fp=b,fn=c,precision=ratio0(a,a+b),recall=ratio0(a,a+c),f1=ratio0(2*a,2*a+b+c),iou=ratio0(s,u),dice=ratio0(2*s,u+s),splits=d.splits.sum(),merges=d.merges.sum(),n=len(d),tol_px=d.tol_px.iloc[0],tol_um=d.tol_um.iloc[0])
        for col in ['f1','iou','precision','recall','boundary_f1','bf1','bf2','bf3','input_db','db']+cols:
            rec['mean_'+col]=d[col].mean();rec['defined_'+col]=d[col].count()
            if col in cols or col in ['f1','iou','boundary_f1']:
                rec['worst_'+col]=d[col].max() if col in cols else d[col].min()
        rows.append(rec)
    for ix,g in t.groupby(['key','scene','method','mode']):
        for rep in [0,1]:
            q=g[(g.rate==0)|(g.rep==rep)].sort_values('rate')
            for col in cols:
                z=q.dropna(subset=[col]);bad=z[z[col]>.1]
                row=dict(zip(['key','scene','method','mode'],ix),rep=rep,metric=col,valid=len(z),clean=q.iloc[0][col],status='none' if len(z)==7 else 'incomplete')
                if len(bad):
                    u=bad.iloc[0];row.update(status='baseline' if u.rate==0 else 'observed' if len(z)==7 else 'observed with gaps',rate=u.rate,psnr=u.input_db,filtered=u.db,error=u[col],recovered=((z.rate>u.rate)&(z[col]<=.1)).any())
                cross.append(row)
    pd.DataFrame(cross).to_csv(B/f'{kind}_critical.csv',index=False)
    scores=pd.DataFrame(rows);scores.to_csv(B/f'{kind}_scores.csv',index=False)
    sub=scores[(scores['mode']=='auto')&(scores.rate==(10 if kind=='native' else 0))]
    print(sub[['key','method','tp','fp','fn','f1','iou','mean_boundary_f1','mean_err_count','mean_err_total_area']].round(4).to_string(index=False))
    if kind!='native':
        q=pd.concat([pd.read_csv(p.parent/'objects.csv') for p in paths])
        q.to_csv(B/f'{kind}_cases.csv',index=False)
        q.groupby(['method','shape','reason']).size().to_csv(B/f'{kind}_misses.csv')
    fig=Figure(figsize=(15,15),layout='constrained')
    for axrow,k in zip(fig.subplots(5,3),cat):
        for ax,col in zip(axrow,['f1','iou','mean_boundary_f1']):
            for (method,mode),d in scores[scores.key==k].groupby(['method','mode']):
                ax.plot(d.rate,100*d[col],'.-' if mode=='auto' else ':',label=method+' '+mode)
            ax.set(ylim=(0,102),title=k+' | '+col,xlabel='Impulse %',ylabel='%')
        axrow[0].legend(fontsize=7,ncol=2)
    fig.suptitle(kind+' | '+('clean-reference stability' if kind=='native' else 'synthetic truth'))
    fig.savefig(B/f'{kind}_noise.png')
    fig=Figure(figsize=(15,10),layout='constrained')
    for ax,col in zip(fig.subplots(3,3).flat,cols):
        for (method,mode),d in t[t.rate>0].groupby(['method','mode']):
            ax.scatter(d.input_db,100*d[col],s=7,alpha=.45,marker='o' if mode=='auto' else 'x',label=method+' '+mode)
        ax.axhline(10,ls=':',color='red');ax.set(title=col,xlabel='Input PSNR dB',ylabel='Absolute error %')
    fig.axes[0].legend(fontsize=6,ncol=2)
    fig.savefig(B/f'{kind}_psnr.png')
if __name__=='__main__':
    import sys
    for name in sys.argv[1:]:summary(name)
