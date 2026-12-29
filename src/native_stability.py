"""Paired transforms. Test only, no parameter selection."""
from native_fields import *
def changes(a,p,c,loc):
    n=len(a)
    refs={}
    for m in methods:
        refs[m,'native']=apply(a,p,c,m)
        refs[m,'transfer']=segment(a,p,m,factor=1.6)
    rows=[]
    for tag,angle,s,d in [('rotate',31,1,0),('shift',0,1,13),('reduce',0,.8,0),('illumination',0,1,0)]:
        M=cv2.getRotationMatrix2D(((n-1)/2,)*2,angle,s)
        M[:,2]+=d
        def warp(u,mask=True):
            return cv2.warpAffine(u.astype('f'),M,(n,n),flags=cv2.INTER_NEAREST if mask else cv2.INTER_LINEAR,borderMode=0 if mask else cv2.BORDER_REFLECT)
        x=nd.gaussian_filter(a.astype('f'),.5*np.sqrt(s**-2-1)) if s<1 else a
        b=warp(x,False)
        if tag=='illumination':b*=np.linspace(.65,1.35,n)
        b=np.clip(b,0,p['peak'])
        q=dict(p,dx=p['dx']/s,k=max(3,2*round((p['k']*s-1)/2)+1))
        valid=nd.binary_erosion(warp(np.ones_like(a))>0,iterations=int(np.ceil(4*q['sigma']/q['dx'])))
        for (m,name),ref in refs.items():
            r=apply(b,q,c,m) if name=='native' else segment(b,q,m,factor=1.6)
            row=dict(**loc,method=m,model=name,transform=tag,dx=q['dx'],valid=valid.sum())
            for key in ['wall','region','edge','network']:
                u=valid&(warp(ref[key])>0);v=valid&r[key]
                row[key]=dice(u,v)
                row[key+'_cc_delta']=nd.label(v)[1]-nd.label(u)[1]
                row[key+'_area_delta_um2']=(v.sum()-u.sum())*q['dx']**2
            rows.append(row)
    return rows
if __name__=='__main__':
    rows=[]
    for m in cat:
        for i in [1,2]:
            a,loc=field(m,i)
            rows.extend(changes(a,params[m.key],choices()[m.key],loc))
        write('stability',rows);print(m.key)
    mark('stability_done',[N/'stability.csv'])
