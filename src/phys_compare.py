"""Native and explicitly synthetic comparison of independent segmentation methods."""
from phys_full import *
from PIL import ImageFont
def thumb(rgb,size=252):
    return Image.fromarray(rgb).resize((size,size),Image.Resampling.LANCZOS)
def overlay(rgb,l,edge):
    im=rgb.copy();im[l>0]=im[l>0]*.5+[6,107,116];im[edge]=[251,168,39]
    return im
def native():
    rows=[];view=Image.new('RGB',(6*256,5*290),'#132331');pen=ImageDraw.Draw(view)
    for j,t in enumerate(fields):
        m=cat[t['key']];st=stack(m,t['z']);a=st[len(st)//2]
        gray=np.uint8(np.clip((a.astype(float)-t['lo'])/(t['hi']-t['lo']),0,1)*255)
        rgb=np.repeat(gray[...,None],3,-1)
        pen.text((5,j*290+6),m.key+'   Z'+str(t['z']),fill='white',font_size=16)
        view.paste(thumb(rgb),(0,j*290+32))
        for i,(k,l,b) in enumerate(classical(st,m),1):
            np.savez_compressed(R/f'{m.key}_{k}.npz',labels=l,detector_boundary=b)
            pic=overlay(rgb,l,b)
            Image.fromarray(pic).save(R/f'{m.key}_{k}.jpg',quality=92)
            pen.text((i*256+5,j*290+6),k,fill='white',font_size=16)
            view.paste(thumb(pic),(256*i,j*290+32))
        with np.load(R/f'{m.key}_{t["z"]}_dev.npz') as data:
            l=data['persistent']
            view.paste(thumb(overlay(rgb,l,core.surface(l>0))),(1280,j*290+32))
            pen.text((1285,j*290+6),'Persistent',fill='white',font_size=16)
        # Identical local footprint for all four independent transfer tests.
        st=get(t);x,y=(0,0) if m.Z==1 else (384,256)
        st=st[:,y:y+512,x:x+512].copy()
        clean={k:(l,b) for k,l,b in classical(st,m)}
        for kind,new,f,s in stress(st,m):
            if kind in ('low','high','median1'):continue
            for k,l,b in classical(new,m,s):
                ref,pred=align(clean[k][0],l,kind);a0,b0=align(clean[k][1],b,kind)
                d,pairs=masks(ref,pred,m.dx,params[m.key]['sigma'])
                p,r,bf=boundary(a0,b0,m.dx,params[m.key]['sigma'])
                rows.append(dict(key=m.key,method=k,kind=kind,**d,detector_precision=p,detector_recall=r,detector_bf=bf))
        print(m.key,flush=True)
    view.save(R/'methods.png')
    pd.DataFrame(rows).to_csv(R/'classical_stability.csv',index=False)
def shapes():
    m=cat['C2_AF555'];rows=[];v0=Image.new('RGB',(6*166,6*190),'#112334');pen=ImageDraw.Draw(v0)
    y,x=np.mgrid[-128:128,-128:128];r=np.hypot(y,x);theta=np.arctan2(y,x)
    def disk(u):return ((x-u)**2+y*y)<44**2
    forms={'circle':r<55,'ellipse':(x/70)**2+(y/41)**2<1,'elongated':(x/90)**2+(y/19)**2<1,'irregular':r<57+12*np.cos(5*theta),'touching':disk(42)|disk(-42),'connected':disk(61)|disk(-61)|((abs(y)<8)&(abs(x)<61))}
    rng=np.random.default_rng(seed)
    for j,(name,mask) in enumerate(forms.items()):
        gt=mask.astype('i')
        if j>=4:gt[(x>=0)&mask]=2
        # Known synthetic labels. Shared bright matrix, low interior and noise.
        a=np.uint16(np.clip(14000*blur((~mask).astype('f'),1.2)+600+rng.normal(0,200,mask.shape),0,m.peak))
        st=np.stack([a]*3);rgb=np.repeat(np.uint8(a/66)[...,None],3,-1)
        v0.paste(thumb(rgb,164),(0,j*190+23));pen.text((4,j*190+3),name,fill='white',font_size=13)
        p=signal(st,m)
        for i,(k,l,b) in enumerate([*classical(st,m),('Persistent',p['labels']*p['body'],core.surface(p['body']))],1):
            met,_=masks(gt,l,m.dx,params[m.key]['sigma'])
            _,_,bf=boundary(core.surface(mask),b,m.dx,params[m.key]['sigma'])
            rows.append(dict(shape=name,method=k,**met,detector_bf=bf))
            v0.paste(thumb(overlay(rgb,l,b),164),(i*166,j*190+23))
            pen.text((i*166+4,j*190+3),k,fill='white',font_size=13)
    v0.save(R/'synthetic.png');pd.DataFrame(rows).to_csv(R/'synthetic.csv',index=False)
if __name__=='__main__':freeze();shapes();native()
