"""Native full-frame research batch. Never promotes a mask to approved status."""
from final_hold import *
R=F
def selected():return json.loads((F/'selection.json').read_text())['selected']
def main_result(a,m,index):
    if selected()=='Adaptive':return detect(a,m,mid=index)
    d=classical0(a[index:index+1],m,'Watershed')
    ids=np.flatnonzero(np.bincount(d['labels'].ravel())[1:])+1
    d['ev']=pd.DataFrame(dict(id=ids,keep=np.isin(ids,np.unique(d['labels'][d['body']]))))
    d.update(cut=None,changed=0.)
    return d
from PIL import Image,ImageDraw
import hashlib,time,os,traceback,sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
B=R/'provisional725'
B.mkdir(exist_ok=True)
def loc(key,z):
    return B/key/f'z{z:04d}'
def job(key,z):
    folder=loc(key,z)
    if (folder/'done.json').exists():return 'cached'
    folder.mkdir(exist_ok=True,parents=True)
    m=cat[key];a=stack(m,z);index=int(z>0);raw=a[index]
    assert raw.shape==(m.Y,m.X) and np.isfinite(raw).all()
    result=main_result(a,m,index)
    l=result['labels'];op=result['opened'];body=result['body'];stable=l*body
    assert not np.any(op&body)
    ev=result['ev'];tab,curves=morphology(stable,m.dx)
    if len(tab):
        tab['eccentricity']=np.sqrt(np.clip(1-(tab.b/tab.a)**2,0,1))
        tab['uid']=[f'{key}_Z{z:04d}_I{i}' for i in tab.id]
        tab=tab.merge(ev,on='id',validate='one_to_one')
        tab['source_key']=key;tab['z']=z;tab['status']='provisional'
        assert tab.px.sum()==body.sum()
    else:tab=pd.DataFrame(columns=['uid','id','px'])
    assert len(tab)==result['n']
    tab.to_csv(folder/'objects.csv',index=False)
    ev.to_csv(folder/'evidence.csv',index=False)
    # 0 material hypothesis, 1 stable enclosed, 2 other enclosed, 3 frame-connected.
    state=np.zeros(raw.shape,'B');state[l>0]=2;state[op]=3;state[body]=1
    Image.fromarray(state).save(folder/'mask.png',compress_level=1)
    np.savez_compressed(folder/'geometry.npz',labels=l.astype('uint32' if l.max()>65535 else 'uint16'),**curves)
    gray=np.uint8(np.clip((raw.astype('f')-raw.min())*255/max(1,np.percentile(raw,99.95)-raw.min()),0,255))
    rgb=np.repeat(gray[...,None],3,-1)
    rgb[body]=rgb[body]*.55+[4,95,100]
    rgb[core.surface(body)]=[255,216,36];rgb[core.surface(state==2)]=[252,93,65]
    rgb[core.surface(op)]=[177,116,232]
    im=Image.fromarray(rgb);draw=ImageDraw.Draw(im)
    for r in tab.itertuples():
        if np.isfinite(r.x_px+r.y_px) and 0<=r.x_px<m.X and 0<=r.y_px<m.Y:
            draw.text((r.x_px,r.y_px),str(r.id),anchor='mm',fill='white',font_size=14,stroke_width=1,stroke_fill='black')
    im.save(folder/'overlay.jpg',quality=90)
    rec=dict(key=key,z=z,channel=m.C,source=m.source,height=m.Y,width=m.X,dx=m.dx,dy=m.dy,dz=m.dz if m.Z>1 else None,method=selected(),changed=result['changed'],mode='2.5D' if m.Z>1 and selected()=='Adaptive' else '2D',status='provisional',raw_sha=hashlib.sha256(raw.tobytes()).hexdigest(),cut=result['cut'],objects=len(tab),unresolved=len(ev)-len(tab),frame_components=nd.label(op)[1],open_fraction=float(op.mean()),area_um2=float(body.sum()*m.dx*m.dy),density_mm2=len(tab)*1e6/(raw.size*m.dx*m.dy),occupancy_pct=100*float(body.mean()),ellipse_fits=int(tab.a.notna().sum()) if len(tab) else 0)
    rec['sizes']={k:(folder/k).stat().st_size for k in ['overlay.jpg','geometry.npz','objects.csv','evidence.csv','mask.png']}
    tmp=folder/'done.tmp';tmp.write_text(json.dumps(rec,allow_nan=False));tmp.replace(folder/'done.json')
    return 'done'
def run(workers=4):
    freeze_rules();test()
    jobs_=[(m.key,z) for m in cat.values() for z in range(m.Z)]
    assert len(set(jobs_))==725
    assert shutil.disk_usage(B).free>12*2**30
    start=time.time()
    with ProcessPoolExecutor(workers) as pool, (B/'execution.log').open('a') as log:
        if not (loc(*jobs_[0])/'done.json').exists():job(*jobs_[0])
        handles={pool.submit(job,k,z):(k,z) for k,z in jobs_}
        for i,h in enumerate(as_completed(handles),1):
            try:msg=h.result()
            except Exception:msg=traceback.format_exc()
            print(time.time(),handles[h],msg,file=log,flush=True)
            if i%25==0 or i<4:print(i,round(time.time()-start),handles[h],msg[-170:],flush=True)
if __name__=='__main__':run(int(sys.argv[1]) if len(sys.argv)>1 else 4)
