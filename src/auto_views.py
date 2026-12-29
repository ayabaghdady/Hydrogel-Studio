from auto_stress import *
from skimage.measure import find_contours
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
def measure(a,dx):
    from auto_ellipse import axes,check
    check()
    loops=[];metrics=[]
    for i,sl in enumerate(nd.find_objects(a),1):
        if not sl:continue
        tile=a[sl]==i
        cs=find_contours(np.pad(tile,1),.5)
        for c in cs:loops.append(np.column_stack([np.full(len(c),i),c[:,1]+sl[1].start-1,c[:,0]+sl[0].start-1]))
        contour=max(cs,key=lambda c:abs(np.dot(c[:-1,0],c[1:,1])-np.dot(c[:-1,1],c[1:,0])))
        xy=contour[:,::-1]*dx
        ok=False;major=minor=angle=rms=np.nan
        if len(xy)>=6:
            try:
                major,minor,angle,rms=axes(xy[:-1])
                ok=np.isfinite([major,minor,angle,rms]).all()
            except (ValueError,np.linalg.LinAlgError,ArithmeticError):pass
        metrics.append(dict(id=i,empirical_um2=tile.sum()*dx**2,major_um=major,minor_um=minor,angle_rad=angle%np.pi,ellipse_um2=np.pi*major*minor/4,normalized_rms=rms,fit_ok=ok,loops=len(cs)))
    return metrics,dict(points=np.concatenate(loops) if loops else np.empty((0,3)),lengths=np.array(list(map(len,loops))))
def run():
    views=Image.new('RGB',(6*202,5*226),'#132136');pen=ImageDraw.Draw(views)
    scores=[];morph=[];agreement=[]
    for t in meta:
        name=t['name'];m=cat[t['key']];w=winner(t);row=fields.index(t) if t in fields else -1
        a=tifffile.imread(ML/'native'/(name+'.tif'))
        rgb=np.repeat(np.uint8(np.clip((a.astype(float)-t['lo'])/(t['hi']-t['lo']),0,1)*255)[...,None],3,-1)
        imgs={'Native':rgb}
        with np.load(D/(name+'_scores.npz')) as maps:
            q=maps['RF']
            for k in paths:
                u=maps[k];conf=np.abs(2*u-1)
                scores.append(dict(name=name,method=k,flip=((u>.5)!=(q>.5)).mean(),ambiguous=(conf<.2).mean(),above_half=(u>.5).mean()))
                if k=='Balanced':
                    for title,x in [('confidence',conf),('uncertainty',1-conf)]:
                        Image.fromarray(np.uint8(x*255)).save(D/f'{name}_{title}.png')
        for k in methods:
            with np.load(D/f'{name}_{k}.npz') as data:
                l=data['labels'];b=data['resolved'];op=data['open_network'];wall=data['barrier']
                assert not (op&b).any() and np.array_equal((l>0)|op,~wall)
                im=rgb.copy();im[b]=im[b]*.4+[5,140,146];im[core.surface(b)]=[255,209,46]
                imgs[k]=im
                if k==w:
                    sel=l*b
                    det,curves=measure(sel,m.dx)
                    np.savez_compressed(D/(name+'_contours.npz'),**curves)
                    for x in det:morph.append(dict(name=name,method=k,**x))
                    vis=im.copy();vis[op]=vis[op]*.65+[88,38,86]
                    Image.fromarray(vis).save(D/(name+'_open.png'))
                    Image.fromarray(b).save(D/(name+'_binary.png'))
                    Image.fromarray(im).save(D/(name+'_overlay.png'))
                    lab=rgb.copy();lab[b]=np.random.default_rng(seed).integers(50,256,(int(l.max())+1,3))[l[b]]
                    Image.fromarray(lab).save(D/(name+'_ids.png'))
        if row>=0:
            for j,k in enumerate(['Native','Sobel','Otsu','RF','Semi2','Balanced']):
                x,y=j*202,row*226
                pen.text((x+3,y+3),name if not j else k,fill='white',font_size=14)
                views.paste(Image.fromarray(imgs[k]).resize((200,200)),(x,y+24))
        sheet=Image.new('RGB',(4*384,3*410),'#112235');draw=ImageDraw.Draw(sheet)
        for j,(k,im) in enumerate(imgs.items()):
            x,y=j%4*384,j//4*410;sheet.paste(Image.fromarray(im).resize((382,382)),(x,y+25))
            draw.text((x+5,y+3),k+('   |   stability pick' if k==w else ''),fill='white',font_size=16)
        sheet.save(D/(name+'_panel.png'))
    views.save(D/'overview.png')
    pd.DataFrame(scores).to_csv(D/'score_shift.csv',index=False)
    pd.DataFrame(morph).to_csv(D/'ellipse_diagnostics.csv',index=False)
    g=pd.concat([pd.read_csv(x) for x in D.glob('*_gate.csv')],ignore_index=True)
    b=g[g.chosen];assert len(b)==80
    b.to_csv(D/'checks.csv',index=False)
    f=g[g.condition=='clean'].copy()
    f['candidate_density_per_mm2']=f.apply(lambda x:x.n/(1024*cat[x['name'][:-2]].dx/1000)**2,axis=1)
    f.to_csv(D/'all_methods.csv',index=False)
    pd.concat([pd.read_csv(x) for x in D.glob('*_sweep.csv')]).to_csv(D/'sweep.csv',index=False)
    fig,ax=plt.subplots(1,2,figsize=(14,5),layout='constrained')
    for axis,col,title in zip(ax,['iou','dn'],['Aligned mask IoU','Absolute relative count change']):
        q=b.pivot(index='name',columns='condition',values=col).drop(columns=['clean'])
        axis.imshow(q,cmap='magma' if col=='dn' else 'viridis',vmin=0,vmax=1,aspect='auto')
        axis.set_xticks(range(len(q.columns)),q.columns,rotation=35,ha='right');axis.set_yticks(range(len(q)),q.index)
        for i,j in np.ndindex(q.shape):axis.text(j,i,f'{q.iloc[i,j]:.2f}',ha='center',va='center',color='black' if q.iloc[i,j]>.65 else 'white')
        axis.set_title(title+' • clean reference')
    fig.savefig(D/'stability.png',dpi=140)
if __name__=='__main__':run()
