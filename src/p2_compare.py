"""Cross-method verification, paired benchmark and compact comparison figures."""
from p2_necks import *
from p2_figures import norm,rgb
import nbformat, tifffile
from PIL import Image as PIL

T=D/'comparison'
T.mkdir(exist_ok=True)
def gather(method):
    d=begin(method)
    base=bundle(method,d);e=extra_dir(method,d)
    return dict(pilot=d/'real.csv',stability=d/'stability.csv',synthetic=d/'synthetic.csv',
        followup=base/'summary.csv',adjusted=e/'adjusted.csv',extra_stress=e/'extra_stress.csv',
        cores=e/'cores.csv',full=e/'context.csv',wide=e/'wide'/'summary.csv')

def control(method):
    e=extra_dir(method,begin(method))
    p=e/'radius_control.csv'
    if p.exists():return pd.read_csv(p)
    m=next(x for x in catalog().itertuples() if x.key=='C2_AF555')
    sig,k,sc,med=profile(m)
    rows=[]
    for dim in [2,3]:
        for shape in shapes:
            a,t,sp=phantom(shape,'base',dim==3)
            b=pre(a,'Bilateral',m.peak,k,sc,med,sig/m.dx)
            img=np.log1p(np.maximum(b.astype('f')-np.percentile(b,10),0)/(1.5*sc))
            r=detect(img,sp,sig,method,gap=3)
            rows.append(dict(method=method,shape=shape,dim=dim,**validate(r,t,sp)))
    write(pd.DataFrame(rows),p)
    return pd.DataFrame(rows)

def checks():
    # Deterministic sanity tests, including no reward for empty-reference matches.
    assert np.isnan(scores(np.zeros(4,bool),np.zeros(4,bool))['dice'])
    for dim in [2,3]:
        a,t,sp=phantom('connected','base',dim==3)
        mask=t>0
        test=validate(dict(region=mask,labels=t,boundary=surface(mask)),t,sp)
        assert all(test[k]==1 for k in ['boundary_f1','dice','instance_f1','pq']) and test['hd95_um']==0
        for method in methods:
            c=detect(np.zeros((64,64) if dim==2 else (5,64,64),'f'),sp,.33,method)
            assert not c['region'].any() and not c['wall'].any()
    for p in (D/'expert').rglob('registration.json'):
        meta=json.loads(p.read_bytes())
        a=tifffile.imread(p.parent/'native.tif')
        assert hashlib.sha256(a.tobytes()).hexdigest()==meta['sha256']
        for k in ['classes','body_ids']:assert tifffile.imread(p.parent/(k+'.tif')).shape==a.shape
    assert len(list((D/'expert').rglob('native.tif')))>=8
    for p in D.rglob('*.png'):
        with PIL.open(p) as im:im.verify()
    for p in D.rglob('*.npz'):
        with np.load(p) as a:
            if {'labels','region','partial'}.issubset(a.files):
                assert np.array_equal(a['labels']>0,a['region']|a['partial'])
                assert not np.any(a['region']&a['accessible'])
                assert not np.any(a['wall']&a['labels'].astype(bool))
    print('PASS: metric controls, constant fields, registered templates, mask invariants',flush=True)

def paired():
    frames={}
    paths=[gather(m) for m in methods]
    for k in paths[0]:
        rows=[pd.read_csv(x[k]) for x in paths]
        cols=[col for col in ['key','seed','mode','shape','condition','rate','preprocessing','hash_input','hash_truth','noise_hash','sha256','variant','kind','dim','x','y','first','last'] if col in rows[0]]
        for r in rows[1:]:pd.testing.assert_frame_equal(rows[0][cols],r[cols])
        frames[k]=pd.concat(rows,ignore_index=True)
        write(frames[k],T/(k+'.csv'))
    frames['radius']=pd.concat([control(m) for m in methods],ignore_index=True)
    write(frames['radius'],T/'radius.csv')
    allbase=pd.concat([frames['synthetic'].query("rate==0 and condition=='base'").assign(branch='A'),
       frames['adjusted'].query("condition=='base'").assign(branch='B'),frames['radius'].assign(branch='B 2 sigma')])
    summary=allbase.groupby(['branch','dim','method'])[['dice','iou','boundary_f1','hd95_um','instance_f1','pq','size_bias_pct']].mean().reset_index()
    write(summary,T/'benchmark.csv')
    print(summary.round(3).to_string(index=False),flush=True)
    return frames,summary

def charts(frames,summary):
    palette=['#126c78','#c05529','#7756ad','#236f3b']
    fig,axes=plt.subplots(2,2,figsize=(13,8),layout='constrained')
    for i,dim in enumerate([2,3]):
        for j,metric in enumerate(['dice','instance_f1']):
            b=axes[i,j]
            g=summary[summary.dim==dim].pivot(index='method',columns='branch',values=metric).loc[methods]
            g.plot.bar(ax=b,rot=0,color=palette,ylim=(0,1.08),xlabel='',legend=i==j==0)
            b.set_title(f'{dim}D   /   '+('Region Dice' if not j else 'Instance F1'))
    fig.suptitle('Synthetic shell references only   •   macro mean over six shapes')
    show(fig,T/'benchmark.png')
    fig,axes=plt.subplots(1,3,figsize=(14,4.5),layout='constrained')
    for k,kind in enumerate(['Raw','Bilateral','Median']):
        for j,m in enumerate(methods):
            a=frames['stability']
            v1=a[(a.method==m)&(a.preprocessing==kind)].groupby('rate').wall_dice.mean()
            axes[k].plot(v1.index*100,v1,'o-',label=m,color=palette[j])
        axes[k].set(title=kind,xlabel='Impulse pixels (%)',ylim=(0,1.03),ylabel='Clean wall Dice')
        axes[k].grid(alpha=.25)
    axes[0].legend()
    fig.suptitle('Native stability only   /   A   •   five fields, two paired seeds')
    show(fig,T/'stability.png')
    fig,ax=plt.subplots(1,2,figsize=(14,5),layout='constrained')
    for j,f in enumerate(['synthetic','adjusted']):
        g=frames[f]
        if j==0:g=g[g.rate==0]
        g=g[g.dim==2].pivot_table(index='condition',columns='method',values='dice')[methods]
        b=ax[j];b.imshow(g,vmin=0,vmax=1,cmap='viridis',aspect='auto')
        b.set_xticks(range(4),methods);b.set_yticks(range(len(g)),g.index)
        for (i,k),value in np.ndenumerate(g.values):b.text(k,i,f'{value:.3f}',ha='center',va='center',color='black' if value>.58 else 'white')
        b.set_title('AB'[j]+'   •   synthetic region Dice')
    show(fig,T/'conditions.png')
    for m in catalog().itertuples():
        f,axes=plt.subplots(1,5,figsize=(16,3.8),layout='constrained')
        a,sp,loc=field(m,2)
        axes[0].imshow(norm(a),cmap='gray');axes[0].set_title('Native')
        for b,method in zip(axes[1:],methods):
            with np.load(bundle(method,begin(method))/'2D'/m.key/'review.npz') as data:
                im=rgb(a)*.65
                im[data['wall']]=[.18,.75,.72]
                im[data['region']]=[1,.74,.18]
                im[data['added']]=[.98,.33,.13]
                b.imshow(im);b.set_title(method)
        for b in axes:b.axis('off')
        f.suptitle(m.key+'   /   B   •   teal candidate barrier, gold enclosed, orange inferred repair')
        show(f,T/(m.key+'.png'))
if __name__=='__main__':
    data,summary=paired()
    charts(data,summary)
    checks()

