"""Matched native fields, physical resampling, common support and candidate masks."""
from v4_review import *
def desc(r,valid,dx):
    reg=r['region']&valid
    ids=r['labels']*reg
    a,b=axes(reg,dx)
    return dict(count=len(np.unique(ids[reg])),area=reg.sum()*dx**2,occupancy=reg.sum()/valid.sum(),
        cc=nd.label(reg)[1],network_cc=nd.label(valid&r['network'])[1],minor=a,major=b)
def field(m,method,j=1):
    p=dict(params[m.key],key=m.key)
    a,loc=sample(m,j)
    factor=locked()[method]
    rows=[]
    for kind in ['raw','bilateral','median']:
        b=prepare(a,p,kind)
        for tag,kw in [('V3',{}),('V4',dict(factor=factor)),('minus',dict(factor=.95*factor)),('plus',dict(factor=1.05*factor)),('log',dict(log=True,factor=factor))]+([('inverse',dict(reverse=True,factor=factor)),('flat',dict(grid=1,factor=factor))] if m.key=='C1_Bright' else []):
            if kind!='raw' and tag not in ['V3','V4']:continue
            r,t=timed(b,p,method,'V3' if tag=='V3' else 'V4',**kw)
            d,ell=measure(r,p['dx'],True)
            rows.append(dict(**loc,method=method,kind=kind,tag=tag,**d,**t))
            if kind=='raw' and tag in ['V3','V4']:
                if tag=='V4':base=r
                if j==1:
                    np.savez_compressed(R/f'{m.key}_{method}_{tag}.npz',**{k:r[k] for k in ['wall','labels','edge','region','uncertain','accessible']})
                    if tag=='V4' and ell:pd.DataFrame(ell).to_csv(R/f'{m.key}_{method}_fits.csv',index=False)
    tests=[]
    n=len(a)
    for name,angle,s,shift in [('rotation',31,1,0),('translation',0,1,13),('scale',0,1.2,0),('zoomout',0,.8,0),('contrast',0,1,0),('illumination',0,1,0)]:
        M=cv2.getRotationMatrix2D(((n-1)/2,)*2,angle,s)
        M[:,2]+=shift
        def warp(u,mask=True):
            return cv2.warpAffine(u.astype('f'),M,(n,n),flags=0 if mask else 1,borderMode=0 if mask else cv2.BORDER_REFLECT)
        b=warp(a,False)
        if name=='contrast':b=.75*b+.25*np.median(a)
        if name=='illumination':b*=np.linspace(.75,1.25,n)
        dx=p['dx']/s
        r=segment(np.clip(b,0,p['peak']),dict(p,dx=dx),method,factor=factor)
        valid=nd.binary_erosion(warp(np.ones_like(a))>0,iterations=int(np.ceil(4*p['sigma']/dx)))
        ref={k:warp(base[k]).astype(base[k].dtype) for k in ['region','labels','network','wall']}
        row=dict(**loc,method=method,transform=name,dx=dx)
        for k in ['region','wall']:
            row[k+'_dice']=old.scores(valid&ref[k],valid&r[k])['dice']
        for label,obj in [('expected',ref),('actual',r)]:
            row.update({label+'_'+k:v for k,v in desc(obj,valid,dx).items()})
        tests.append(row)
    return rows,tests
if __name__=='__main__':
    rows=[];tests=[]
    for m in cat:
        for j in [1,2]:
            for method in methods:
                a,b=field(m,method,j)
                rows.extend(a);tests.extend(b)
        table('native',rows);table('alignment',tests)
        print(m.key,len(rows),flush=True)
