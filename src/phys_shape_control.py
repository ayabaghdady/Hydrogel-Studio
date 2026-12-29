"""Second synthetic appearance domain. No parameter updates."""
from phys_compare import *
def shapes():
    m=cat['C2_AF555'];rows=[];v0=Image.new('RGB',(6*166,6*190),'#112334');pen=ImageDraw.Draw(v0)
    y,x=np.mgrid[-128:128,-128:128];r=np.hypot(y,x);theta=np.arctan2(y,x)
    def disk(u):return ((x-u)**2+y*y)<44**2
    forms={'circle':r<55,'ellipse':(x/70)**2+(y/41)**2<1,'elongated':(x/90)**2+(y/19)**2<1,'irregular':r<57+12*np.cos(5*theta),'touching':disk(42)|disk(-42),'connected':disk(61)|disk(-61)|((abs(y)<8)&(abs(x)<61))}
    rng=np.random.default_rng(seed)
    for j,(name,mask) in enumerate(forms.items()):
        gt=mask.astype('i')
        if j>=4:gt[(x>=0)&mask]=2
        # Known synthetic labels. Shared bright rim, low interior and noise.
        a=np.uint16(np.clip(14000*blur((nd.binary_dilation(mask,iterations=6)&~mask).astype('f'),1.2)+600+rng.normal(0,200,mask.shape),0,m.peak))
        st=np.stack([a]*3);rgb=np.repeat(np.uint8(a/66)[...,None],3,-1)
        v0.paste(thumb(rgb,164),(0,j*190+23));pen.text((4,j*190+3),name,fill='white',font_size=13)
        p=signal(st,m)
        for i,(k,l,b) in enumerate([*classical(st,m),('Persistent',p['labels']*p['body'],core.surface(p['body']))],1):
            met,_=masks(gt,l,m.dx,params[m.key]['sigma'])
            _,_,bf=boundary(core.surface(mask),b,m.dx,params[m.key]['sigma'])
            rows.append(dict(shape=name,method=k,**met,detector_bf=bf))
            v0.paste(thumb(overlay(rgb,l,b),164),(i*166,j*190+23))
            pen.text((i*166+4,j*190+3),k,fill='white',font_size=13)
    v0.save(R/'synthetic_rim.png');pd.DataFrame(rows).to_csv(R/'synthetic_rim.csv',index=False)
if __name__=='__main__':freeze();shapes()
