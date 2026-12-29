"""Paired clean-reference barrier stability only, no label-based evaluation."""
from hyb_classical import *
from qc_native import psnr
from p2_trials import corrupt
def compare():
    rows=[]
    for m in v.catalog().itertuples():
        p=params[m.key]
        a=plane(m,0)[0][320:704,320:704]
        n=len(a)
        for tag in ['rotate','translate','scale','illumination','contrast','attenuate']+[str(x) for x in core.cfg['noise_rates']]:
            s=.8 if tag=='scale' else 1
            q=dict(p,dx=p['dx']/s,k=max(3,2*round((p['k']*s-1)/2)+1))
            mat=cv2.getRotationMatrix2D(((n-1)/2,)*2,31 if tag=='rotate' else 0,s)
            if tag=='translate':mat[:,2]+=13
            def warp(u,mask=True):
                return cv2.warpAffine(u.astype('f'),mat,(n,n),flags=0 if mask else 1,borderMode=0 if mask else cv2.BORDER_REFLECT)
            b=warp(nd.gaussian_filter(a.astype('f'),.5*np.sqrt(s**-2-1)) if s<1 else a,False)
            rate=0
            if tag=='illumination':b*=np.linspace(.65,1.35,n)
            elif tag=='contrast':b=.75*b+.25*np.median(b)
            elif tag=='attenuate':b*=.5
            elif tag.startswith('0.'):
                rate=float(tag);b=corrupt(a,m.peak,rate,cfg['seed'])
            b=b.clip(0,m.peak)
            valid=nd.binary_erosion(warp(np.ones_like(a))>0,iterations=int(np.ceil(4*q['sigma']/q['dx'])))
            for pre in ['native','median']:
                x=a if pre=='native' else nd.median_filter(a,size=int(p['k']))
                y=b if pre=='native' else nd.median_filter(b,size=q['k'])
                ref=barriers(smooth(x,p),p)[0];out=barriers(smooth(y,q),q)[0]
                for method,w in ref.items():
                    u=valid&(warp(w)>0);v1=valid&out[method];den=u.sum()+v1.sum()
                    rows.append(dict(key=m.key,method=method,pre=pre,test=tag,rate=rate,
                        input_psnr=psnr(a,b,m.peak) if rate else np.nan,barrier_dice=2*(u&v1).sum()/den if den else np.nan,
                        area_drift_pct=100*abs(v1.sum()/u.sum()-1) if u.any() else np.nan))
        pd.DataFrame(rows).to_csv(H/'probe.csv',index=False)
        print(m.key)
    stamp(H,'probe_done',[H/'probe.csv',Path(__file__)])
if __name__=='__main__':compare()
