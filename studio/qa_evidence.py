"""Additional descriptive checks, no fitting."""
from studio.qa_runs import *
from auto_methods import manual
from matplotlib.figure import Figure
def evidence():
    rows=[];shapes=[];volumes=[]
    for k,m in cat.items():
        if m.Z==1:
            manual0,wall=manual(k)
            doc=json.loads(next((ROOT/'data/annotations').glob(f'{k}_0_review_*.json')).read_text(encoding='utf-8-sig'))
            y,x=doc['y'],doc['x'];h,w=wall.shape
            for name,l in np.load(A/f'{k}_0_development.npz').items():
                a=l[y:y+h,x:x+w]>0
                rows.append(dict(key=k,method=name,interior=manual0.sum(),material=wall.sum(),interior_covered=a[manual0].mean(),wall_included=a[wall].mean()))
        else:
            c=pd.read_csv(D/k/'components.csv')
            assert np.allclose(c.volume_um3,c.voxels*m.dx*m.dy*m.dz)
            assert np.isfinite(c.surface_um2).all() and c.surface_um2.min()>0
            s=json.loads((D/k/'stack.json').read_text())
            assert len(c)==s['components'] and np.isclose(c[c.state==1].volume_um3.sum(),s['eligible_volume_um3'])
            volumes.append(dict(key=k,dx=m.dx,dz=m.dz,components=len(c),eligible=s['enclosed'],um3=s['eligible_volume_um3']))
        for scene in range(6):
            p=A/f'sim{scene}_{k}'
            gt=np.load(p/'truth.npz',allow_pickle=False)
            lab=gt['labels']
            predicted=np.load(p/'auto_0_0.npz')['labels']
            x,y,v,_=overlap(lab,predicted);matched=dict(assign(x,y,v,.5))
            for i,kind in enumerate(gt['shapes'],1):
                shapes.append(dict(key=k,scene=scene,id=i,kind=kind,matched=i in matched,best_iou=v[x==i].max(initial=0)))
    for name,l in [('sparse',rows),('targets',shapes),('volumes',volumes)]:
        t=pd.DataFrame(l);t.to_csv(A/(name+'.csv'),index=False)
        print(t if name!='targets' else t.groupby('kind').matched.agg(['size','sum','mean']))
    fig=Figure(figsize=(14,14),layout='constrained')
    for j,(k,axes) in enumerate(zip(cat,fig.subplots(5,5))):
        p=A/f'sim{j}_{k}'
        for ax,file,title in zip(axes,['native_counts','truth','auto_0_0','raw_10_0','auto_10_0'],['Clean','Truth IDs','Automatic 0%','Raw 10%','Automatic 10%']):
            a=cv2.imread(str(p/(file+'.png')),-1)
            if a.ndim==2:ax.imshow(a,cmap='gray' if file!='truth' else 'nipy_spectral')
            else:ax.imshow(a[:,:,::-1])
            ax.set_title(k+' '+title);ax.axis('off')
    fig.suptitle('Generated benchmark • green matched • pink extra • red missed • white truth boundary')
    fig.savefig(A/'comparison.png')
if __name__=='__main__':evidence()
