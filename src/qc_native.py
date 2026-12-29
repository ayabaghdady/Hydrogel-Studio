"""Blocked native pilot. Measurement proxies never stand in for truth."""
import hashlib, json, os, sys, time
from pathlib import Path
import cv2,numpy as np,pandas as pd,psutil
from scipy import ndimage as nd
import phase1_v3 as v
import qc_engine as eng
from p2_core import scores,validate,methods
from p2_trials import phantom,corrupt,shapes
from p2_data import compressed,write
Q=v.ROOT/'results/qc_v2'
Q.mkdir(parents=True,exist_ok=True)
C=json.loads((v.ROOT/'configs/qc_v1.json').read_text(encoding='utf-8-sig'))
def digest(a):return hashlib.sha256(a.tobytes()).hexdigest()
def rss():return psutil.Process().memory_info().peak_wset/2**20 if hasattr(psutil.Process().memory_info(),'peak_wset') else psutil.Process().memory_info().rss/2**20

def sample(m,j,side=None,slab=1):
    """Fixed paired fields in array coordinates. Calibration never reads a test field."""
    n=C['width']; side=side or n
    x,y=[round((size-n)*f)+(n-side)//2 for size,f in zip((m.X,m.Y),C['xy'][j])]
    z=round((m.Z-1)*C['z'][j])
    h=slab//2
    with v.czifile.CziFile(str(v.ROOT/m.source)) as c:
        a=np.stack([v.read(c,m,p)[y:y+side,x:x+side].copy() for p in range(z-h,z+h+1)]).squeeze()
    return a,dict(key=m.key,split=C['split'][j],x=x,y=y,z=z,first=z-h,last=z+h,width=side,sha=digest(a))

def calibrate(a,m):
    """Scale and range from the calibration field only. Preserve the Phase 1 estimator."""
    peaks=v.profiles(a.astype('f'),1)
    if not peaks:raise ValueError('No usable scanline widths on '+m.key)
    width=float(np.median([p[2] for p in peaks]))*m.dx
    sig=max(m.dx/np.sqrt(2),width/6)
    k=max(3,2*round((np.sqrt(12*(sig/m.dx)**2+1)-1)/2)+1)
    return dict(dx=m.dx,dz=m.dz,bits=m.bits,peak=m.peak,mean=a.mean(),p10=np.percentile(a,10),
        p995=np.percentile(a,99.5),sat_pct=100*(a==m.peak).mean(),noise=max(1.,v.noise(a.astype('f'))),
        n_peaks=len(peaks),width_um=width,sigma=sig,k=int(k),channel=m.channel)

def prepare(a,p,kind):
    """Paired XY controls, including bilateral followed by optional CLAHE."""
    if a.ndim==3:return np.stack([prepare(t,p,kind) for t in a])
    b=a.astype('f');mx=p['peak'];k=p['k'];s=p['sigma']/p['dx']
    if kind=='raw':return b
    if kind=='median':return nd.median_filter(b,size=k,mode='reflect')
    if kind=='gaussian':return nd.gaussian_filter(b,s)
    if kind not in ['bilateral','bilateral_CLAHE']:raise ValueError(kind)
    b=cv2.bilateralFilter(b/mx,k,2*p['noise']/mx,s,borderType=cv2.BORDER_REFLECT)*mx
    if kind.endswith('CLAHE'):
        b=cv2.createCLAHE(clipLimit=2.,tileGridSize=(4,4)).apply(np.rint(b*(65535/mx)).astype('uint16')).astype('f')*(mx/65535)
    return b

def run(a,p,method,**kw):
    sp=(p['dx'],)*2 if a.ndim==2 else (p['dz'],p['dx'],p['dx'])
    sig=p['sigma']*kw.pop('scale',1.)
    # Log compression is a hypothesis, matched to a linear control.
    if kw.pop('log',True):a=np.log1p(np.maximum(a.astype('f')-np.percentile(a,10),0)/(3*p['noise']))
    return eng.detect(a,sp,sig,method,radius=kw.pop('radius',p['width_um']),**kw)

def measure(r,dx,fit=False):
    """Field counts include non-elliptical IDs. Occupancy counts the union once."""
    reg=r['region']; ids=np.where(reg,r['labels'],0).astype('i')
    u,n=np.unique(ids[ids>0],return_counts=True)
    total=int(reg.sum()); px=reg.size
    result=dict(count=len(u),area_px2=total,area_um2=total*dx*dx,density_px2=len(u)/px,
        density_mm2=len(u)*1e6/(px*dx**2),occupancy_pct=100*total/px,
        mean_area_px2=total/len(u) if len(u) else np.nan,
        connected=nd.label(reg)[1],network_cc=r['components'],wall_pct=100*r['wall'].mean(),
        uncertain_pct=100*r['uncertain'].mean(),frame_pct=100*r['accessible'].mean(),
        signal_cut=r['cut'],gradient_cut=r['gcut'])
    rows=[]
    if fit:
        for i,sl in enumerate(nd.find_objects(ids),1):
            if sl is None:continue
            local=(ids[sl]==i).astype('uint8')
            contours,_=cv2.findContours(local,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
            pts=max(contours,key=cv2.contourArea)
            size=int(local.sum())
            rec=dict(id=i,empirical_px2=size,empirical_um2=size*dx**2,fit='underdetermined')
            if len(pts)>=5:
                try:
                    (x,y),(w,h),theta=cv2.fitEllipseDirect(pts.astype('f'))
                    aa,bb=max(w,h)/2,min(w,h)/2
                    if bb>0 and np.isfinite([x,y,w,h,theta]).all():
                        angle=(theta+(90 if h>w else 0))%180
                        phi=np.deg2rad(angle)
                        xx,yy=pts[:,0,:].T.astype(float)
                        tx=(xx-x)*np.cos(phi)+(yy-y)*np.sin(phi)
                        ty=-(xx-x)*np.sin(phi)+(yy-y)*np.cos(phi)
                        residual=np.sqrt(np.mean((np.hypot(tx/aa,ty/bb)-1)**2))
                        theory=np.pi*aa*bb
                        rec.update(fit='diagnostic',cx=x+sl[1].start,cy=y+sl[0].start,a_px=aa,b_px=bb,
                            a_um=aa*dx,b_um=bb*dx,theta_deg=angle,theory_px2=theory,theory_um2=theory*dx**2,
                            relative_difference_pct=100*(theory-size)/size,radial_rms=residual)
                except cv2.error:rec['fit']='solver_failed'
            rows.append(rec)
        result.update(fitted=sum('a_px' in t for t in rows),
            theory_px2=sum(t.get('theory_px2',0) for t in rows) if any('a_px' in t for t in rows) else np.nan)
    return result,rows

def psnr(a,b,peak):
    mse=np.mean((a.astype(float)-b.astype(float))**2)
    return 10*np.log10(peak**2/mse) if mse else np.inf

def experiments(m):
    a,loc=sample(m,0);p=calibrate(a,m)
    print(m.key,p,flush=True)
    dest=Q/m.key
    write(pd.DataFrame([{**loc,**p}]),dest/'calibration.csv')
    for j in range(3):
        a,loc=sample(m,j)
        f=dest/loc['split']
        if (f/'native.csv').exists():continue
        s=time.perf_counter()
        rows=[];objs=[];save={'raw':a}
        prepared={k:prepare(a,p,k) for k in C['filters']}
        for method in methods:
            cases=[(k,k,{}) for k in ['bilateral','raw','median','gaussian','bilateral_CLAHE']]
            cases.extend([(n,'bilateral',kw) for n,kw in [
                ('low',dict(factor=.95)),('high',dict(factor=1.05)),('inverse',dict(reverse=True)),
                ('linear',dict(log=False)),('narrow',dict(scale=.9)),('broad',dict(scale=1.1)),
                ('radius_half',dict(radius=p['width_um']/2)),('grid2',dict(grid=2))]])
            if method in ('Sobel','Canny'):cases.extend([('grad_low','bilateral',dict(grad_factor=.95)),('grad_high','bilateral',dict(grad_factor=1.05))])
            if method=='Canny':cases.extend([('ratio35','bilateral',dict(ratio=.35)),('ratio45','bilateral',dict(ratio=.45))])
            if method!='Otsu':cases.extend([('floor40','bilateral',dict(ratio_floor=.40)),('floor50','bilateral',dict(ratio_floor=.50))])
            for name,k,kw in cases:
                b=prepared[k];r=run(b,p,method,**kw)
                if name=='bilateral':
                    ref=r
                    for field in ['wall','region','accessible','uncertain','labels','edge']:
                        save[method+field]=r[field]
                if name in C['filters']:save[method+'_'+name]=r['region']
                if name in ['high','low','inverse']:save[method+'_'+name]=r['region']
                met,items=measure(r,p['dx'],name in C['filters'])
                for item in items:
                    if 'cx' in item:item.update(source_x=item['cx']+loc['x'],source_y=item['cy']+loc['y'])
                    objs.append({**loc,'method':method,'case':name,**item})
                rows.append({**loc,'method':method,'case':name,'mode':k,**met,
                    'wall_dice':scores(r['wall'],ref['wall'])['dice'],'region_dice':scores(r['region'],ref['region'])['dice'],
                    'psnr':psnr(a,b,p['peak']),'barrier_cc':nd.label(r['wall'],np.ones((3,3)))[1]})
        compressed(f/'masks.npz',**save)
        write(pd.DataFrame(objs),f/'fits.csv')
        write(pd.DataFrame(rows),f/'native.csv')
        print(m.key,j,len(rows),len(objs),round(time.perf_counter()-s,1),rss(),flush=True)
if __name__=='__main__':
    for m in v.catalog().itertuples():experiments(m)

