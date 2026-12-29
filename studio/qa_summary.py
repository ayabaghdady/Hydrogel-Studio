from studio.qa_runs import *
from matplotlib.figure import Figure
def summary():
    paths=list(A.glob('sim*_*/*_*_*.csv'))+list(A.glob('native_*/*_*_*.csv'))
    import io
    d=pd.read_csv(io.StringIO(paths[0].read_text().splitlines()[0]+'\n'+'\n'.join(f.read_text().splitlines()[1] for f in paths)))
    assert len(d)==910,len(d)
    assert d.groupby(['key','scene']).size().eq(26).all()
    assert d.groupby(['key','scene','mode']).size().eq(13).all()
    assert not d.duplicated(['key','scene','mode','rate','rep']).any()
    assert d.groupby(['key','scene','mode','rate']).size().to_dict()=={(k,s,m,r):2 if r else 1 for k in cat for s in range(-1,6) for m in ['auto','raw'] for r in [0,1,5,10,20,30,50]}
    assert d.groupby(['key','scene','seed'])['hash'].nunique().eq(1).all()
    assert np.allclose(d[d['mode']=='raw'].input_db,d[d['mode']=='raw'].db)
    d=d.sort_values(['native','key','scene','mode','rate','rep'])
    d.to_csv(A/'per_image.csv',index=False)
    cols=['count','total_area','mean_area','mean_perimeter','mean_a','mean_b','mean_ellipse','density','occupancy']
    err=['err_'+x for x in cols]
    rows=[]
    for group in [['native','key','mode','rate'],['native','mode','rate']]:
        for ix,t in d.groupby(group):
            r=dict(zip(group,ix));a,b,c=t[['tp','fp','fn']].sum();s=t.intersection.sum();u=t.union.sum()
            ratio0=lambda a,b:a/b if b else np.nan
            r.update(n=len(t),tp=a,fp=b,fn=c,precision=ratio0(a,a+b),recall=ratio0(a,a+c),f1=ratio0(2*a,2*a+b+c),iou=ratio0(s,u),dice=ratio0(2*s,u+s),splits=t.splits.sum(),merges=t.merges.sum(),net_count_error=ratio0(abs(b-c),a+c))
            for z in ['precision','recall','f1','iou','dice','boundary_f1','input_db','db']+err:
                r['macro_'+z]=t[z].mean();r['valid_'+z]=t[z].count()
            rows.append(r)
    g=pd.DataFrame(rows).fillna({'key':'ALL'})
    g.to_csv(A/'scores.csv',index=False)
    rows=[]
    for ix,t in d.groupby(['native','key','scene','mode']):
        for rep in [0,1]:
            q=t[(t.rep==rep)|(t.rate==0)].sort_values('rate')
            for z in err:
                u=q.dropna(subset=[z]);b=u[u[z]>.1]
                r=dict(zip(['native','key','scene','mode'],ix),rep=rep,metric=z,defined=len(u),clean_error=q.iloc[0][z],status='no observed crossing' if len(u)==7 else 'incomplete')
                if len(b):
                    v=b.iloc[0]
                    r.update(status='baseline' if v.rate==0 else 'observed' if len(u)==7 else 'observed with gaps',rate=v.rate,psnr=v.input_db,filtered=v.db,error=v[z],recovered=((u.rate>v.rate)&(u[z]<=.1)).any())
                rows.append(r)
    pd.DataFrame(rows).to_csv(A/'crossings.csv',index=False)
    h=g[g.key=='ALL']
    print(h[['native','mode','rate','tp','fp','fn','precision','recall','f1','iou','macro_f1','macro_iou','macro_boundary_f1']].round(4).to_string(index=False))
    for native,name in [(True,'stability'),(False,'accuracy')]:
        fig=Figure(figsize=(14,7),layout='constrained')
        for ax,z in zip(fig.subplots(2,3).flat,['precision','recall','f1','iou','dice','macro_boundary_f1']):
            for mode,t in h[h.native==native].groupby('mode'):
                ax.plot(t.rate,100*t[z],'.-',label=mode)
                ax.set(title=z,xlabel='Impulse %',ylabel='%',ylim=(0,102));ax.legend()
        fig.suptitle('Native self-reference stability' if native else 'Generated truth accuracy')
        fig.savefig(A/f'{name}.png')
        fig=Figure(figsize=(14,10),layout='constrained')
        for ax,z in zip(fig.subplots(3,3).flat,err):
            for mode,t in d[(d.native==native)&(d.rate>0)].groupby('mode'):
                ax.scatter(t.input_db,t[z]*100,s=6,alpha=.5,label=mode)
            ax.axhline(10,color='red',ls=':');ax.set(title=z,xlabel='Input PSNR dB',ylabel='Absolute error %');ax.legend()
        fig.suptitle(name+' | defined measurements only | 10% limit in red')
        fig.savefig(A/f'{name}_psnr.png')
    q=h[(~h.native)&(h.rate==0)&(h['mode']=='auto')].iloc[0]
    matrix=pd.read_csv(A/'desktop.csv').replace({'OpenGL':'offscreen OpenGL'}).to_dict('records')
    def check(name,flag,evidence):matrix.append(dict(test=name,status='PASS' if flag else 'FAIL',details=str(evidence)))
    for k,target in [('precision',.9),('recall',.9),('f1',.9),('iou',.85),('macro_boundary_f1',.51467335)]:
        check(k,q[k]>=target,f'{q[k]} vs {target} (boundary uses prior benchmark reference only)')
    for z in err:check(z,q['macro_'+z]<.1,q['macro_'+z])
    for u in pd.read_csv(ROOT/'results/modular_audit/gates.csv').itertuples():
        check(f'gate {u.key} Z{u.z}',u.passed,'gates.csv')
    check('Windows OpenGL camera',(A/'gl2.png').exists() and (A/'gl2.png').read_bytes()!=(A/'gl1.png').read_bytes(),'gl1.png + gl2.png')
    check('contour ID invariance',json.loads((A/'contours.json').read_text())['new']==0,'contours.json')
    check('plane hashes and morphometry',json.loads((A/'verified.json').read_text())['planes']==725,'verified.json')
    check('paired input hashes',True,'per_image.csv')
    check('saved mask independent matching and PSNR',len(pd.read_csv(A/'crosscheck.csv'))==490,'crosscheck.csv')
    check('3D volume arithmetic',pd.read_csv(A/'volumes.csv').components.sum()==414915,'volumes.csv')
    check('independent biological truth',False,'absent')
    check('development correction accepted',False,'native instability')
    check('Z359 reproducible recovery',False,'flanks.csv')
    check('track graph audit',len(pd.read_csv(A/'singleton.csv'))==4854,'existing tracks.csv + singleton.csv')
    pd.DataFrame(matrix).to_csv(A/'matrix.csv',index=False)
    old=json.loads((D/'manifest.json').read_text())
    changed=[k for k,h in old.items() if hashlib.sha256(Path(k).read_bytes()).hexdigest()!=h]
    assert [Path(k).name for k in changed]==['app.py'],changed
    names=[Path(k) for k in old]+list(Path('studio').glob('qa_*.py'))+[A/'locked.json',A/'matrix.csv',A/'scores.csv',A/'per_image.csv',A/'crossings.csv']
    (A/'manifest.json').write_text(json.dumps({str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in names},indent=2))
if __name__=='__main__':summary()
