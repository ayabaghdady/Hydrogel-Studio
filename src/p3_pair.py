"""Paired field correspondence and edge evidence at recovered boundaries."""
from p3_full import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
def paired():
    keys=['C1_Bright','C1_DsRed']
    A=[];L=[];rows=[]
    fig,ax=plt.subplots(2,3,figsize=(15,9),layout='constrained')
    for j,key in enumerate(keys):
        m=cat[key];a=stack(m,0)[0].astype('f')
        s=params[key]['sigma']/m.dx
        pre=signal(a[None],m)['pre']
        edge=np.hypot(*np.gradient(pre));edge=np.minimum(edge,np.percentile(edge,99))
        A.append((edge-edge.mean())/edge.std())
        p=loc(key,0);d=pd.read_csv(p/'objects.csv')
        l=np.load(p/'geometry.npz')['labels']
        L.append(np.array(Image.open(p/'mask.png'))==1)
        g=np.uint8(np.clip((a-a.min())*255/(np.percentile(a,99.95)-a.min()),0,255))
        rgb=np.repeat(g[...,None],3,axis=-1)
        x=rgb.copy()
        for name,color in [('Sobel',[250,170,30]),('Canny',[40,240,240])]:
            b=np.load(old/f'{key}_{name}.npz')['detector_boundary'].astype(bool)
            x[b]=color
            dist=cv2.distanceTransform((~b).astype('B'),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)
            y,i=np.where(core.surface(L[-1]));k=l[y,i]
            for r in d.itertuples():
                rows.append(dict(key=key,id=r.id,prior=r.prior,method=name,within_sigma=(dist[y[k==r.id],i[k==r.id]]<=s).mean()))
        rgb[np.isin(l,d.id[~d.prior])]=[0,225,172]
        rgb[np.isin(l,d.id[d.prior])]=[25,130,220]
        for c,(img,title) in enumerate([(pre,key+'   local contrast'),(x,'Sobel gold / Canny cyan'),(rgb,'New green / retained blue')]):
            ax[j,c].imshow(img,cmap='gray');ax[j,c].set_title(title);ax[j,c].axis('off')
    fig.savefig(R/'pair.png',dpi=180)
    pd.DataFrame(rows).to_csv(R/'paired_edges.csv',index=False)
    rows=[]
    for name,y,x in [('global',slice(None),slice(None))]+[(str(i)+str(j),u,v) for i,u in enumerate([slice(0,1028),slice(1028,None)]) for j,v in enumerate([slice(0,1232),slice(1232,None)])]:
        a,b=[np.ascontiguousarray(q[y,x]) for q in A]
        (dx,dy),resp=cv2.phaseCorrelate(a.copy(),b.copy(),cv2.createHanningWindow(a.shape[::-1],cv2.CV_32F))
        U,V=[q[y,x] for q in L]
        def overlap(dx,dy):
            h,w=U.shape
            def span(d,t):return slice(max(0,-d),min(t,t-d))
            dx,dy=round(dx),round(dy)
            l=U[span(dy,h),span(dx,w)];p=V[span(-dy,h),span(-dx,w)]
            return (l&p).sum()/max(1,(l|p).sum())
        rows.append(dict(field=name,dx=dx,dy=dy,response=resp,edge_corr=np.mean(a*b),native_iou=overlap(0,0),shifted_iou=overlap(dx,dy)))
    print(pd.DataFrame(rows));pd.DataFrame(rows).to_csv(R/'registration.csv',index=False)
if __name__=='__main__':paired()
