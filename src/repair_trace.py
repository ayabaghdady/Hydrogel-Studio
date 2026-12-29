from final_full import *
from phys_model import cut as robust
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
B0=root/'results/native_repair'
B0.mkdir(exist_ok=True)
def trace():
    m=cat['C3_AF555'];p=params[m.key];s=p['sigma']/m.dx
    st=stack(m,217);a=st[1];b=clean(a,m,'auto')
    d=detect(st,m)
    u=smooth(b,p);cut=d['cut'];cc,sz,op=label(u<=cut)
    dist=cv2.distanceTransform((cc>0).astype('B'),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)
    w=2*max(1,round(3*s))+1
    peaks=(dist>0)&(dist==cv2.dilate(dist,np.ones((w,w),'B')))
    mk,n=nd.label(peaks,np.ones((3,3)))
    ref=np.array(Image.open(old/'provisional725'/m.key/'z0217/mask.png'))==1
    saved=np.array(Image.open(loc(m.key,217)/'mask.png'))==1
    assert np.array_equal(saved,d['body'])
    rows=[]
    for name,v,th in [('raw relative Otsu',smooth(a,p),None),('filtered relative Otsu',u,cut),('native Otsu',blur(b.astype('f'),s),None),('native robust',blur(b.astype('f'),s),'mad'),('native robust 2 sigma',blur(b.astype('f'),2*s),'mad')]:
        if th is None:th=float(core.threshold_otsu(v))+(locked(dict(key=m.key))['Otsu']['f']-1)*abs(float(core.threshold_otsu(v)))
        if th=='mad':th=robust(v,1)
        l,size,o=label(v<=th)
        rows.append(dict(stage=name,threshold=th,low=(v<=th).mean(),frame=o.mean(),enclosed=(l>0).mean(),largest_px=size.max(),components=(size>0).sum(),prior_in_frame=o[ref].mean(),prior_in_wall=(v[ref]>th).mean()))
    pd.DataFrame(rows).to_csv(B0/'trace.csv',index=False)
    print(pd.DataFrame(rows).round(5).to_string(index=False))
    before=nd.label(u<=cut)[0];g=cv2.magnitude(cv2.Sobel(u,-1,1,0),cv2.Sobel(u,-1,0,1))
    e=np.zeros(d['labels'].max()+1);e[d['ev'].id]=d['ev'].edge
    fig,axes=plt.subplots(4,3,figsize=(14,18),layout='constrained')
    for ax,(name,img) in zip(axes.flat,[('Native log display',np.log1p(a.astype(float))),('Blind filter changes',(a!=b).astype(float)),('Signed local correction',u),('Thresholded low signal',u<=cut),('Connected components',before%23),('Frame connected',op),('Enclosed EDT in µm',dist*m.dx),('Marker plateaus',peaks),('Sobel magnitude',g),('Rim score',e[d['labels']]),('Frozen candidates',d['body']),('Physical02 diagnostic only',ref)]):
        ax.imshow(img,cmap='magma',interpolation='nearest');ax.set_title(name);ax.axis('off')
    fig.savefig(B0/'trace.png',dpi=150)
    record=dict(min=int(a.min()),max=int(a.max()),median=float(np.median(a)),noise=p['noise'],changed=int((a!=b).sum()),markers=n,watershed=len(d['ev']),selected=d['n'],excluded=len(d['ev'])-d['n'],single=int((np.bincount(d['labels'][d['body']])==1).sum()),sigma_px=s)
    print(record);(B0/'trace.json').write_text(json.dumps(record))
if __name__=='__main__':trace()
