"""Calibrated wall and lumen marker competition. Never pass labels to the detector."""
from studio.bt_probe import *
from auto_methods import manual
from skimage.segmentation import watershed
def compete(st,m):
    dx,s,r=sampling(m)
    bright=m.key=='C1_Bright'
    a=st[0].astype('f')*(-1 if bright else 1)
    # Normalize by slowly varying local mean and RMS over several wall widths.
    p=params[m.key];rad=r/dx
    raw=blur(a,s);background=blur(raw,6*rad)
    u=raw-background
    rms=np.sqrt(blur(u*u,6*rad)+p['noise']**2)
    v=u/rms
    def grad(q):return cv2.magnitude(cv2.Sobel(q,-1,1,0),cv2.Sobel(q,-1,0,1))
    g=np.maximum(grad(v),2*grad(blur(v,2*s)))
    # Bilateral marker competition with a gradient barrier at both physical scales.
    h=threshold_otsu(v);edge=threshold_otsu(g)
    markers=np.zeros(v.shape,'i')
    markers[(v<min(h,0))&(g<edge)]=1
    markers[(v>max(h,0))&(g<edge)]=2
    terrain=g/(edge+1e-8)
    basin=watershed(terrain,markers,connectivity=1)==1
    cc,sz,op=label(basin)
    dist=core_distance(cc>0,dx)
    # Exclude non-enclosed and low-contrast structures, preserve them for review.
    rim=core.surface(cc>0)
    def mean(mask,u):
        return np.bincount(cc[mask],weights=u[mask],minlength=len(sz))/np.maximum(1,np.bincount(cc[mask],minlength=len(sz)))
    peak=cv2.dilate(g,np.ones((2*round(s)+1,)*2,'B'))
    support=mean(rim,(peak>=edge).astype('f'))
    ok=(maxima(cc,dist,len(sz))>=r)&(support>=.5)&(mean(rim,v)>mean(cc>0,v))
    ok[0]=False
    ids,mk,_=split(cc*ok[cc],v,dx,r,s,'final')
    out=eligible(ids,dx,r)[0]
    return out,dict(basin=cc,markers=markers,peaks=mk,gradient=g,normalized=v,open=op)
def predict(st,m):
    l,debug=compete(st,m)
    old=run0(st,m,mode='raw')['measured']
    # Preserve all baseline objects. No union of overlapping shapes.
    off=int(old.max());a=old.copy()
    near=cv2.dilate((old>0).astype('B'),np.ones((3,3),'B'))>0
    add=np.bincount(l[near],minlength=int(l.max())+1)==0;add[0]=False
    use=add[l];a[use]=off+l[use]
    return dict(Modular=old,Competition=l,Augment=a),debug
def dev(j):
    k=list(cat)[j];m=cat[k];st=stack(m,0);rows=[]
    doc=json.loads(next((ROOT/'data/annotations').glob(f'{k}_0_review_*.json')).read_text(encoding='utf-8-sig'))
    interior,wall=manual(k)
    x,y=doc['x'],doc['y']
    for seed in [0,202000,202001]:
        b=filtered(st if not seed else noisy(st,m,10,seed),m,'auto')
        result,debug=predict(b,m)
        if not seed:
            refs=result
            np.savez_compressed(B/f'{k}_dev.npz',**result,**debug)
            for name,l in result.items():
                t,loops=morphology(l,m.dx)
                t.to_csv(B/f'{k}_{name}.csv',index=False)
                png(B/f'{k}_{name}.png',overlay(st[0],l,tab=t))
            png(B/f'{k}_seeds.png',(debug['markers']*120).astype('B'))
        for name,l in result.items():
            detected=l[y:y+wall.shape[0],x:x+wall.shape[1]]>0
            rows.append(dict(key=k,seed=seed,method=name,interior=detected[interior].mean(),wall=detected[wall].mean(),**metric(refs[name],l,m.dx)))
        print(k,seed,flush=True)
    pd.DataFrame(rows).to_csv(B/f'{k}_dev.csv',index=False)
if __name__=='__main__':
    with ProcessPoolExecutor(2) as pool:list(pool.map(dev,[1,0]))
