"""Backend contracts, edge cases and fixed 3D equivariance screen."""
from studio.backend import *
from studio.volume import run as volume
from mod_native import cat,metric
import psutil
log=[]
def test():
    for k,m in cat.items():
        a=read(k,m.Z//2)[:128,:128]
        for mode in ('none','median','blind','gaussian','average','bilateral','clahe'):
            f=pre(a,m,mode,3);assert f.shape==a.shape and f.max()<=m.peak
        log.append(k+' filters OK')
    m=cat['C1_Bright']
    a=read(m.key,0)[None,800:1120,900:1220]
    for name in METHODS:
        d=analyze(a,m,name,'blind',3,False)
        assert d['measured'].shape==a.shape[1:]
        log.append(name+' OK')
    for error,fn in [(InterruptedError,lambda:run(m.key,0,cancel=lambda:True)),(ValueError,lambda:run(m.key,0,volume=True)),(ValueError,lambda:run(m.key,1)),(MemoryError,lambda:volume(np.broadcast_to(np.uint16(0),(200,300,300)),(1,1,1),65535))]:
        try:fn()
        except error:log.append(error.__name__+' expected')
        else:raise AssertionError
    assert psnr(np.zeros(4),np.ones(4),1)==0
    assert np.isinf(psnr(a,a,m.peak))
    assert np.isnan(metric(np.zeros((3,3),int),np.zeros((3,3),int),1)['iou'])
    log.append('PSNR and empty masks OK')
def equivariance():
    rows=[]
    for k,m in cat.items():
        if m.Z==1:continue
        a=np.load(OUT/'volume'/(k+'.npy'));s=np.array([m.dz,m.dy,m.dx])
        ref=volume(a,s,m.peak)['labels']
        for op in ('rotate90','shift4','scale75','contrast','illumination'):
            sp=s.copy();t=ref
            if op=='rotate90':b=np.rot90(a,axes=(1,2)).copy();t=np.rot90(t,axes=(1,2))
            if op=='shift4':b=np.pad(a[:,:,:-4],((0,0),(0,0),(4,0)),mode='reflect')
            if op=='scale75':
                b=np.stack([cv2.resize(q,(72,72),interpolation=cv2.INTER_AREA) for q in a])
                t=nd.zoom(t,(1,.75,.75),order=0);sp[1:]/=.75
            if op=='contrast':b=(.8*a+.2*a.mean()).astype('uint16')
            if op=='illumination':b=np.minimum(a*np.linspace(.8,1.2,a.shape[-1]),m.peak).astype('uint16')
            y=volume(b,sp,m.peak)['labels']
            if op=='shift4':t=t[:,:,:-4];y=y[:,:,4:]
            rows.append(dict(key=k,transform=op,**{i:v for i,v in metric(t,y,m.dx).items() if i not in ('density','err_density')}))
    pd.DataFrame(rows).to_csv(OUT/'volume/transforms.csv',index=False)
if __name__=='__main__':
    test();equivariance()
    log.append('Peak working set MiB '+str(psutil.Process().memory_info().peak_wset/2**20))
    (OUT/'tests/checks.txt').write_text('\n'.join(log))
    print(log)
