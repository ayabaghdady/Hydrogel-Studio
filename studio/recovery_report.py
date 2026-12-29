from studio.backend import *
from matplotlib.figure import Figure
from PIL import Image
p=OUT/'recovery'
def review():
    out=p/'blinded';out.mkdir(exist_ok=True)
    jobs=[('C1_DsRed',0),('C1_Bright',0),('C2_AF555',89),('C2bis_AF555',61),('C3_AF555',181),('C3_AF555',299)]
    fig=Figure(figsize=(12,8),layout='constrained');rows=[]
    for ax,i in zip(fig.subplots(2,3).flat,[4,1,5,2,0,3]):
        k,z=jobs[i];m=catalog()[k];size=768
        x=(m['X']-size)//2;y=(m['Y']-size)//2
        if not z:x=0;y=0
        tile=read(k,z)[y:y+size,x:x+size];name='B'+str(len(rows)+1)
        Image.fromarray(tile).save(out/(name+'.tif'))
        lo,hi=np.percentile(tile,[1,99.5])
        ax.imshow(tile,cmap='gray',vmin=lo,vmax=hi);ax.set_title(name);ax.axis('off')
        rows.append(dict(name=name,key=k,z=z,x=x,y=y,dx=m['dx'],priority='1' if i in (0,4,5) else '2',p01=lo,p995=hi))
    fig.savefig(out/'overview.jpg',dpi=150)
    pd.DataFrame(rows).to_csv(p/'blind_key.csv',index=False)
def summary():
    d=pd.read_csv(p/'planar.csv');v=pd.read_csv(p/'spatial.csv')
    assert len(d)==320 and len(v)==288
    s=d[d.kind=='sim'].groupby(['method','rate'])
    q=s[['tp','fp','fn','splits','merges','recovered','lost','delta_fp']].sum()
    q['precision']=q.tp/(q.tp+q.fp);q['recall']=q.tp/(q.tp+q.fn);q['f1']=2*q.tp/(2*q.tp+q.fp+q.fn)
    q=q.join(s[['iou','dice','boundary_f1','err_count','err_total_area']].mean())
    q.to_csv(p/'synthetic.csv')
    print(q.query('rate in [0,5,10]').round(3).to_string())
    f=d[d.kind=='field'].groupby(['method','rate']).agg({'count':'sum','f1':'mean','iou':'mean','err_count':'mean','err_total_area':'mean'})
    print(f.round(4));f.to_csv(p/'field_summary.csv')
    rows=[]
    for a,method,metrics in [(d,'method',[k for k in d if k.startswith('err_')]),(v,'mode',['volume_error','surface_error','porosity_error','err_count'])]:
        for (k,z,kind,n),g in a.groupby(['key','z','kind',method]):
            for metric in metrics:
                valid=g.dropna(subset=[metric]).sort_values('rate')
                above=valid[valid[metric]>.1]
                row=dict(key=k,z=z,kind=kind,method=n,metric=metric,defined=len(valid),status='undefined' if valid.empty else 'no crossing')
                if len(above):
                    first=above.iloc[0];row.update(status='baseline' if first.rate==0 else 'observed',rate=first.rate,psnr=first.input_db,filtered_db=first.db,error=first[metric],recovered=bool(((valid.rate>first.rate)&(valid[metric]<=.1)).any()))
                rows.append(row)
    pd.DataFrame(rows).to_csv(p/'critical.csv',index=False)
    fig=Figure(figsize=(12,8),layout='constrained')
    for ax,(a,key,title) in zip(fig.subplots(2,2).flat,[(q.reset_index(),'method','Synthetic 2D F1'),(d[d.kind=='native'],'method','Native 2D crop stability'),(v[v.kind=='phantom'],'mode','Synthetic 3D F1'),(v[v.kind=='fresh'],'mode','Native 3D stability')]):
        for n,g in a.groupby(key):
            h=g.groupby('rate').f1.mean()
            ax.plot(h.index,h.values,'.-',label=n)
        ax.legend();ax.set(title=title,xlabel='Impulse (%)',ylabel='Object F1 (defined cases only)',ylim=(-.03,1.05))
    fig.savefig(p/'comparison.png')
if __name__=='__main__':review();summary()
