"""Case-level diagnostic plates. Native colors indicate disagreement only."""
from eval_metrics import *
from PIL import ImageDraw
def view(job):
    path=directory(job);j,i=job;m=cat[fields[j]['key']]
    with np.load(path/'case.npz') as data:
        st=data['native'];gt=data['truth'];partial=data['partial'];ext=data['exterior']
        native=st[len(st)//2]
    n=native.shape[0]
    a,b=np.percentile(native,[.2,99.8])
    rgb=np.repeat(np.uint8(np.clip((native.astype(float)-a)*245/max(b-a,1),0,245))[...,None],3,axis=-1)
    sheet=Image.new('RGB',(4*n,3*(n+40)),'#101e2c');pen=ImageDraw.Draw(sheet)
    def add(idx,label,img):
        x=idx%4*n;y=idx//4*(n+40)
        sheet.paste(Image.fromarray(img),(x,y+40));pen.text((x+8,y+7),label,fill='white',font_size=19)
    add(0,path.name,rgb)
    with np.load(path/'raw0.npz') as d:
        if i<0:
            pic=rgb.copy();pal=np.random.default_rng(42).integers(50,255,(10,3)).astype('B')
            pic[gt>0]=pal[gt[gt>0]];pic[partial]=[189,122,246];pic[ext]=[60,60,60]
            add(1,'Truth IDs | violet partial',pic)
            pic=rgb.copy();pic[gt>0]=[0,190,183];add(2,'Target | complete only',pic)
        else:
            pic=rgb.copy();p=d['Physical02']>0;q=d['Physical03']>0
            pic[p&q]=[13,190,162];pic[p&~q]=[245,163,32];pic[q&~p]=[97,153,255]
            add(1,'Both teal | 02 gold | 03 blue',pic)
            pic=rgb.copy()
            for k,c in [('Sobel',[255,164,50]),('Canny',[27,230,220])]:pic[load(d,k)[1]]=c
            add(2,'Sobel gold | Canny cyan',pic)
        for u,k in enumerate(alg):
            l=d[k];pic=rgb.copy()
            if i<0:
                pairs=assign(*overlap(gt,l)[:3],.5)
                hit=np.isin(l,[r[1] for r in pairs]);miss=(gt>0)&~np.isin(gt,[r[0] for r in pairs])
                pic[miss]=[66,151,255];pic[(l>0)&~hit]=[245,92,66];pic[hit]=[38,191,129]
                pic[core.surface(miss)]=[55,175,255]
                label=k+'   TP '+str(len(pairs))+'   FP '+str(len(np.unique(l))-1-len(pairs))+'   FN '+str(9-len(pairs))
            else:
                pic[l>0]=pic[l>0]*.46+[3,116,111];pic[core.surface(l>0)]=[255,218,58]
                label=k+'   '+str(len(np.unique(l))-1)+' sections'
            add(3+u,label,pic)
    sheet.save(path/'plate.jpg',quality=93)
    return rgb
def review():
    chosen=[(0,0),(1,0),(2,1),(3,2),(4,2)]
    out=Image.new('RGB',(4*512,5*554),'#112334');pen=ImageDraw.Draw(out)
    for row,job in enumerate(chosen):
        path=directory(job);pic=view(job)
        with np.load(path/'raw0.npz') as d:
            k=fields[job[0]]['key'];m=cat[k]
            st=np.load(path/'case.npz')['native']
            part=baseline(st,m)['opened']
            p=d['Physical02']>0;q=d['Physical03']>0
            other=np.sum([d[b]>0 for b in alg[:4]],axis=0)
            for col,(label,mask,color) in enumerate([(path.name,p&False,[0,0,0]),('Shared / 02-only / 03-only',p&q,[0,190,160]),('Other methods only',~(p|q)&(other>=2),[245,116,67]),('Frame connection',part,[163,104,235])]):
                x=col*512;y=row*554;u=pic.copy()
                u[mask]=u[mask]*.35+np.array(color)*.65
                if col==1:
                    u[p&~q]=[255,179,49];u[q&~p]=[64,164,255]
                out.paste(Image.fromarray(u),(x,y+42));pen.text((x+8,y+8),label,font_size=21,fill='white')
    out.save(E/'review.jpg',quality=94)
if __name__=='__main__':
    for job in jobs2:view(job)
    review()
