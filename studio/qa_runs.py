"""Paired testing with checkpointed per-input predictions and separated references."""
from studio.final_verify import *
from eval_metrics import compare_one,measure,assign
import final_hold as sim
from concurrent.futures import ProcessPoolExecutor
from scipy import ndimage as ndi
A=OUT/'final_validation'
Z=[0,0,112,82,359]
def png(path,a):
    assert cv2.imwrite(str(path),a,[cv2.IMWRITE_PNG_COMPRESSION,2])
def display_img(a):
    lo,hi=np.percentile(a[::4,::4],[1,99.7])
    return np.clip((a.astype('f')-lo)*255/max(1,hi-lo),0,255).astype('B')
def overlay(a,l,gt=None,state=None,tab=None):
    im=cv2.cvtColor(display_img(a),cv2.COLOR_GRAY2BGR)
    if gt is not None:
        x,y,v,_=overlap(gt,l);pairs=assign(x,y,v,.5)
        im[gt>0]=(0,0,235)
        im[np.isin(gt,[i for i,j in pairs])]=(90,90,90)
        im[l>0]=(255,80,240)
        im[np.isin(l,[j for i,j in pairs])]=(80,220,30)
        im[core.surface(gt>0)]=(255,255,255)
    else:
        if state is not None:
            for n,color in [(3,(170,30,160)),(2,(0,170,255))]:
                b=state==n;im[b]=im[b]*.6+np.array(color)*.4
        if tab is not None:
            for r in tab.itertuples():
                c=(round(r.x_px),round(r.y_px))
                dx=np.sqrt(r.area/r.px)
                cv2.ellipse(im,c,(round(r.a/dx),round(r.b/dx)),r.angle_deg if np.isfinite(r.angle_deg) else 0,0,360,(255,90,235),1)
                cv2.putText(im,str(r.id),c,0,.45,(0,255,255),1,cv2.LINE_AA)
        im[find_boundaries(l)]=(50,255,40)
    return im
def evaluate(job):
    j,scene=job;k=list(cat)[j];m=cat[k];native=scene<0
    p=A/(f'native_{k}' if native else f'sim{scene}_{k}');p.mkdir(exist_ok=True)
    if native:
        a=stack(m,Z[j]);gt=None
    else:
        sim.policy['seed']=71304911+scene*10000
        a,gt,partial,exterior,shapes,z=sim.simulate(j,scene%3)
        # vary optical transition width relative to the generator by acquisition PSF
        if scene>=3:
            a=np.stack([blur(u,sampling(m)[1]) for u in a])
        np.savez_compressed(p/'truth.npz',labels=gt,partial=partial,exterior=exterior,shapes=shapes,stack=a)
        png(p/'truth.png',gt.astype('uint16'))
    i=len(a)//2
    png(p/'native_counts.png',a[i])
    refs={}
    for rate in [0,1,5,10,20,30,50]:
        for rep in range(2 if rate else 1):
            seed=3810000+100000*(1+scene)+j*1000+100*rep+rate
            b=noisy(a,m,rate,seed)
            if not rep:png(p/f'input{rate}.png',b[i])
            digest=hashlib.sha256(b.tobytes()).hexdigest()
            for mode in ['auto','raw']:
                tag=f'{mode}_{rate}_{rep}';file=p/(tag+'.csv')
                if file.exists() and rate:continue
                st=filtered(b,m,mode)
                d=run0(st,m,mode='raw')
                l=d['measured']
                if not rate:
                    ref=l if native else gt
                    refs[mode]=(ref,measure(ref,m.dx))
                    if native and mode=='auto':
                        with np.load(D/k/f'section{Z[j]}.npz') as f:assert np.array_equal(l,unpack(f,'instances')*(unpack(f,'state')==1))
                ref,orig=refs[mode]
                meta=dict(key=k,scene=scene,native=native,z=Z[j] if native else z,rate=rate,rep=rep,mode=mode,seed=seed,hash=digest,input_db=db(a,b,m),db=db(a,st,m))
                r,_,_=compare_one(ref,l,orig,measure(l,m.dx),core.surface(l>0),core.surface(ref>0),m,meta,[])
                r.update(intersection=np.sum((ref>0)&(l>0)),union=np.sum((ref>0)|(l>0)))
                if not rep:
                    if mode=='auto':png(p/f'filtered{rate}.png',st[i])
                    png(p/(tag+'.png'),overlay(st[i],l,gt,d['state'] if not rate else None,d['objects'] if not rate else None))
                    np.savez_compressed(p/(tag+'.npz'),labels=l)
                temp=file.with_suffix('.tmp')
                pd.DataFrame([r]).to_csv(temp,index=False);os.replace(temp,file)
                del d
    print(p.name,flush=True)
if __name__=='__main__':
    import sys
    jobs=[(j,-1) for j in [4,1,2,3,0]] if sys.argv[1]=='native' else [(j,h) for h in range(6) for j in range(5)]
    with ProcessPoolExecutor(2) as pool:list(pool.map(evaluate,jobs))
