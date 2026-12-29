from final_full import *
def rgb0(a):
    x,y=np.percentile(a,[.1,99.9])
    return np.repeat(np.uint8(np.clip((a.astype(float)-x)*255/max(1,y-x),0,255))[...,None],3,axis=-1)
def put(sheet,x,y,a,title):
    n=len(a)
    sheet.paste(Image.fromarray(a),(x*n,y*(n+38)+38))
    ImageDraw.Draw(sheet).text((x*n+5,y*(n+38)+8),title,font_size=16,fill='white')
def instances(g,l,ellipses=False):
    a=rgb0(g);d=measure(l,1.)[1]
    if not ellipses:
        colors=np.random.default_rng(42).integers(50,246,(int(l.max())+1,3),dtype='B')
        a[l>0]=colors[l[l>0]]
    for r in d.itertuples():
        if not np.isfinite(r.a):continue
        pos=round(r.x_px),round(r.y_px)
        if ellipses:cv2.ellipse(a,pos,(round(r.a),round(r.b)),float(np.nan_to_num(r.angle_deg)),0,360,(255,190,20),1)
        elif r.a>6:cv2.putText(a,str(r.Index),pos,cv2.FONT_HERSHEY_SIMPLEX,.36,(255,255,255),1,cv2.LINE_AA)
    return a
def views():
    gallery=Image.new('RGB',(320*5,358*5),'#112334')
    for folder in sorted((F/'holdout').iterdir()):
        k=folder.name.rsplit('_',1)[0];j=list(cat).index(k)
        with np.load(folder/'truth.npz') as data:
            st=data['st'];a=st[len(st)//2];gt=data['labels'];partial=data['partial']
        sheet=Image.new('RGB',(320*4,358*3),'#112334')
        g=rgb0(a);put(sheet,0,0,g,folder.name)
        pic=instances(a,gt);pic[partial]=[168,104,235]
        put(sheet,1,0,pic,'Truth / violet partial')
        if folder.name.endswith('_1'):put(gallery,0,j,g,k);put(gallery,1,j,pic,'Reference')
        with np.load(folder/'clean.npz') as data:
            for i,method in enumerate(alg+['Adaptive'],2):
                l=data[method];pairs=assign(*overlap(gt,l)[:3],.5)
                hit=np.isin(l,[r for _,r in pairs]);miss=(gt>0)&~np.isin(gt,list(dict(pairs)))
                pic=g.copy();pic[miss]=[48,144,240];pic[(l>0)&~hit]=[248,95,52];pic[hit]=[0,179,128];pic[core.surface(miss)]=[55,175,255]
                text=f'{method}   TP {len(pairs)}  FP {len(np.unique(l))-1-len(pairs)}  FN {11-len(pairs)}'
                put(sheet,i%4,i//4,pic,text)
                if method in ['Watershed','Otsu','Adaptive'] and folder.name.endswith('_1'):
                    put(gallery,{'Otsu':2,'Watershed':3,'Adaptive':4}[method],j,pic,text)
        sheet.save(folder/'comparison.jpg',quality=94)
    gallery.save(F/'holdout.jpg',quality=95)
    out=Image.new('RGB',(512*5,550*5),'#112334')
    blind=F/'blind';blind.mkdir(exist_ok=True)
    for j,i in [(0,0),(1,0),(2,1),(3,2),(4,2)]:
        path=directory((j,i));m=cat[fields[j]['key']]
        with np.load(path/'case.npz') as file:st=file['native']
        for n,b in enumerate(st):Image.fromarray(b).save(blind/f'field{j+1}_{n-len(st)//2:+d}.png')
        a=st[len(st)//2];g=rgb0(a)
        put(out,0,j,g,path.name)
        with np.load(path/'raw0.npz') as f:
            for col,k in [(1,'Watershed'),(2,'Physical02')]:
                u=g.copy();u[core.surface(f[k]>0)]=[255,175,25];put(out,col,j,u,k)
        l=np.load(F/'stress'/(path.name+'.npz'))['labels']
        put(out,3,j,instances(a,l),'Adaptive IDs');put(out,4,j,instances(a,l,True),'Ellipse fits')
    out.save(F/'methods.png')
    rows=[]
    for t in fields[:2]:
        k=t['key'];m=cat[k];inner,wall=manual(k)
        l=prediction(get(t),m)
        rows.append(dict(key=k,interior=(l[inner]>0).mean(),wall=(l[wall]>0).mean()))
    pd.DataFrame(rows).to_csv(F/'sparse.csv',index=False)
if __name__=='__main__':views()
