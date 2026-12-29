"""Independent test-only simulation and native crops. No fitting."""
from p3_model import *
from concurrent.futures import ProcessPoolExecutor
from PIL import Image
import hashlib,sys
E=root/'results/detection_audit'
E.mkdir(exist_ok=True)
alg=['Sobel','Canny','Otsu','Watershed','RF','Semi2','Hybrid','Physical02','Physical03']
rates=[0,1,5,10,20,30,50]
depths=[[0],[0],[52,112,163],[26,82,119],[140,217,299]]
jobs2=[(j,i) for j in range(5) for i in range(-3,len(depths[j]))]
def render(st,m,i,rng):
    # Synthetic instance partitions are prescribed before signal generation.
    n=384;y,x=np.indices((n,n));lab=np.zeros((n,n),'i');shapes=[]
    theta=rng.uniform(0,np.pi)
    def place(cx,cy,a,b,ang,shape):
        u=(x-cx)*np.cos(ang)+(y-cy)*np.sin(ang)
        v=(y-cy)*np.cos(ang)-(x-cx)*np.sin(ang)
        r=np.hypot(u/a,v/b)
        if shape=='irregular':r+=.15*np.sin(5*np.arctan2(v,u))+.08*np.cos(3*np.arctan2(v,u))
        lab[(r<=1)&(lab==0)]=len(shapes)+1
        shapes.append(shape)
    f=rng.uniform(.8,1.08)
    place(60,63,38*f,38*f,0,'circle')
    place(180,66,50*f,26*f,theta,'ellipse')
    place(310,66,50*f,11*f,theta+.8,'elongated')
    place(69,202,43*f,40*f,theta,'irregular')
    place(155,162,9*f,9*f,0,'small')
    place(234,177,32,32,0,'touching')
    place(296,177,32,32,0,'touching')
    place(135,300,42,37,0,'channel')
    place(243,300,42,37,0,'channel')
    band=(abs(y-300)<=6)&(x>=135)&(x<=243)
    lab[band]=np.where(x[band]<189,8,9)
    partial=(x-382)**2+(y-290)**2<43**2
    exterior=y>362+6*np.sin(x/35)
    full=(lab>0)|partial
    p=params[m.key];s=p['sigma']/m.dx
    frames=[];af=m.Z>1
    for z,plane in enumerate(st):
        a=plane.astype('f')
        q=np.percentile(a,[10,35,65,90,98])
        lo,hi=(q[1],q[4]) if af else (q[0],q[3])
        # Perturb lateral limits of adjacent slices, central truth stays exact.
        delta=z-len(st)//2
        b=np.roll(full,round(delta*m.dz/m.dx) if af else 0,axis=1)
        wall=nd.distance_transform_edt(~b)
        rim=np.exp(-.5*((wall-2*s)/(2*s))**2)*(~b)
        base=[.06,.22,.85][-i-1]
        model=(base*(~b)+(1-base)*rim)
        model*=np.where((x>115)&(x<225)&(y<215),.52,1.)
        model[exterior]=0
        if m.key=='C1_Bright':model=1-model
        # Low-frequency field and fine texture from this native plane
        src=a[:n,:n];bg=cv2.blur(src,(61,61))
        noise=src-blur(src,s)
        tex=np.clip(noise,-3*p['noise'],3*p['noise'])
        lamp=bg-np.median(bg)
        u=lo+(hi-lo)*blur(model.astype('f'),s)+lamp+np.roll(tex,int(rng.integers(n)),axis=0)
        frames.append(np.clip(np.rint(u),0,m.peak).astype('uint16'))
    return np.stack(frames),lab,partial,exterior,shapes
def case(job):
    j,i=job;t=fields[j];m=cat[t['key']];z=depths[j][max(0,i)]
    a=stack(m,z)
    seed0=871221+j*100+i
    syn=i<0
    if syn:
        a,l,p,e,h=render(a,m,i,np.random.default_rng(seed0));x=y=0
    else:
        x=(m.X-512)//2;y=(m.Y-512)//2
        a=a[:,y:y+512,x:x+512].copy()
        l=np.zeros((512,512),'i');p=e=l>0;h=[]
    return a,m,dict(truth=l,binary=l>0,partial=p,exterior=e,shapes=h,z=z,x=x,y=y,dx=m.dx,peak=m.peak,seed=seed0)
def directory(job):
    j,i=job
    return E/(fields[j]['key']+('_sim'+str(-i) if i<0 else '_z'+str(depths[j][i])))
def run_methods(a,m):
    lock=locked(dict(key=m.key))
    pre=prepare(a,m,alg[:7])
    for k in alg[:7]:
        d=segment(pre,k,lock[k]['f'],m,neck=lock[k]['neck'])
        yield k,d['labels']*d['body'],d['wall'] if k in ['Sobel','Canny'] else core.surface(d['body'])
    for k,fn in zip(alg[-2:],[baseline,signal]):
        d=fn(a,m)
        yield k,d['labels']*d['body'],core.surface(d['body'])
def run(job):
    path=directory(job);path.mkdir(exist_ok=True)
    st,m,meta0=case(job)
    np.savez_compressed(path/'case.npz',native=st,**meta0)
    for r in rates:
        rng=np.random.default_rng(meta0['seed']*100+r)
        noisy=st.copy()
        for plane in noisy:
            idx=rng.choice(plane.size,round(plane.size*r/100),replace=False)
            plane.flat[idx]=rng.integers(2,size=len(idx))*m.peak
        for mode,a in [('raw',noisy),('median',median(noisy))]:
            f=path/f'{mode}{r}.npz'
            if f.exists():continue
            def psnr(b):
                mid=len(st)//2
                mse=np.mean((st[mid].astype(float)-b[mid])**2)
                return 10*np.log10(float(m.peak)**2/mse) if mse else np.inf
            out=dict(input_db=psnr(noisy),db=psnr(a))
            for k,l,b in run_methods(a,m):
                out[k]=l.astype('int32')
                if k in alg[:2]:out[k+'_edge']=np.packbits(b)
            with f.with_suffix('.tmp').open('wb') as file:np.savez_compressed(file,**out)
            f.with_suffix('.tmp').replace(f)
    print(path.name,flush=True)
def sparse_eval(j):
    t=fields[j];m=cat[t['key']];a=get(t)
    b,w=manual(m.key)
    rows=[]
    for k,l,_ in run_methods(a,m):
        rows.append(dict(key=m.key,method=k,interior=b.sum(),wall=w.sum(),interior_covered=(l[b]>0).mean(),wall_included=(l[w]>0).mean()))
    pd.DataFrame(rows).to_csv(E/(m.key+'_sparse.csv'),index=False)
if __name__=='__main__':
    with ProcessPoolExecutor(4) as pool:
        list(pool.map(run,jobs2))
        list(pool.map(sparse_eval,[0,1]))
