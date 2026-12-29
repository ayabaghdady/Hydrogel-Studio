from mod_native import *
from final_views import rgb0
from PIL import Image,ImageDraw
def markerpic(g,markers):
    b=g.copy()
    for sl in nd.find_objects(markers):
        if sl is None:continue
        y,x=[(s.start+s.stop)//2 for s in sl]
        cv2.drawMarker(b,(x,y),(255,135,0),cv2.MARKER_CROSS,28,5)
    return b
def view(job):
    k,z=job;m=cat[k];st=stack(m,z)
    p=M/f'{k}_{z}'
    for _ in range(600):
        if (p/'scores.csv').exists():break
        time.sleep(2)
    a=st[len(st)//2];g=rgb0(a)
    w=630;h=round(w*m.Y/m.X)
    im=Image.new('RGB',(4*w,3*(h+42)),'#14283a');pen=ImageDraw.Draw(im)
    def panel(i,name,img):
        x=i%4*w;y=i//4*(h+42)
        pen.text((x+8,y+7),name,font_size=22,fill='white')
        im.paste(Image.fromarray(img).resize((w,h),Image.Resampling.LANCZOS),(x,y+42))
    def overlay(l):
        x=g.copy();x[l>0]=x[l>0]*.5+[10,110,108]
        x[cv2.dilate(core.surface(l>0).astype('B'),np.ones((3,3),'B'))>0]=[255,177,40]
        return x
    panel(0,f'{k}  Z{z} | native',g)
    with np.load(p/'labels0.npz') as data:
        panel(1,'All enclosed regions',overlay(data['region']))
        panel(2,'Persistent peaks before merging',markerpic(g,data['markers']))
        inst=data['instances'];state=data['state']
        def colored(l):
            pal=np.random.default_rng(42).integers(50,255,(int(l.max())+1,3),dtype='B')
            pic=g//3;pic[l>0]=pal[l[l>0]];return pic
        panel(3,'Individual instances',colored(inst))
        c=g.copy();ell=g.copy();pts=data['points']
        for q in np.split(pts,np.cumsum(data['lengths'].astype(int))[:-1]):
            if len(q):cv2.polylines(c,[np.rint(q[:,1:]).astype('int32')],True,(37,255,190),3)
        if (data['measured']>0).any():
            for r in pd.read_csv(p/'objects0.csv').itertuples():
                pos=round(r.x_px),round(r.y_px)
                cv2.ellipse(ell,pos,(round(r.a/m.dx),round(r.b/m.dx)),float(np.nan_to_num(r.angle_deg)),0,360,(255,195,40),3)
                cv2.putText(c,str(r.id),pos,cv2.FONT_HERSHEY_SIMPLEX,.8,(255,255,255),2,cv2.LINE_AA)
        panel(4,'Measured contours and IDs',c);panel(5,'Ellipse fits',ell)
        x=g.copy()
        for v,color in [(2,[255,112,21]),(3,[153,117,242])]:x[state==v]=x[state==v]*.44+.56*np.array(color)
        panel(6,'Orange unresolved | violet open',x)
    panel(7,'Previous repair | clean',overlay(np.load(folder(k,z)/'full.npz')['labels']))
    for i,r in enumerate([0,5,10]):
        l=np.load(p/f'labels{r}.npz')['measured']
        panel(8+i,f'{r}% | {np.unique(l).size-1} measurable',colored(l))
    if job in focus:
        prior=np.load(M/f'{k}_{z}_old5.npz')
        b=prior['cc'];mk=prior['markers']
        sl=np.flatnonzero(mk.ravel())
        _,at=np.unique(mk.ravel()[sl],return_index=True)
        par=np.bincount(b.ravel()[sl[at]]).argmax()
        yy,xx=np.where(b==par);bounds=(int(xx.min()),int(yy.min()),int(xx.max()),int(yy.max()))
        pic=markerpic(g,mk);cv2.rectangle(pic,bounds[:2],bounds[2:],(255,60,62),7)
        panel(11,'5% old seeds | worst parent in red',pic)
        y0,y1=yy.min(),yy.max()+1;x0,x1=xx.min(),xx.max()+1
        crop=np.s_[y0:y1,x0:x1]
        new=np.load(p/'labels5.npz');old=prior['labels']
        inspect=Image.new('RGB',(3*610,2*655),'#102332');pen2=ImageDraw.Draw(inspect)
        for i,(name,q) in enumerate([('Native',g),('Old internal holes • red',g.copy()),('Old markers',markerpic(g,mk)),('Old measured splits',colored(old)),('New markers',markerpic(g,new['markers'])),('New measured splits',colored(new['measured']))]):
            if i==1:q[cv2.dilate(prior['holes'].astype('B'),np.ones((3,3),'B'))>0]=[255,50,45]
            tile=Image.fromarray(q[crop]);tile.thumbnail((604,604))
            x=i%3*610;y=i//3*655;inspect.paste(tile,(x,y+45));pen2.text((x+5,y+5),name,font_size=23,fill='white')
        inspect.save(p/'failure.jpg',quality=96)
        (p/'bounds.json').write_text(json.dumps(dict(parent=int(par),bounds_xyxy=bounds,markers=int((b.ravel()[sl[at]]==par).sum()))))
    else:panel(11,'Previous frozen adaptive',overlay(np.array(Image.open(loc(k,z)/'mask.png'))==1))
    im.save(p/'comparison.jpg',quality=94)
if __name__=='__main__':
    with ProcessPoolExecutor(2) as pool:list(pool.map(view,native_jobs))
    html='<meta charset=utf-8><title>Modular audit</title><style>body{background:#142439;color:white;font:18px system-ui;margin:4%}a{color:#8cdaca}img{width:100%}</style><h1>Native component audit</h1><a href="REPORT.md">Report</a> · <a href="gates.csv">Quality gates</a>'
    for k,z in native_jobs:
        p=M/f'{k}_{z}'
        html+='<h2>'+p.name+'</h2>'
        for f in p.glob('*.jpg'):
            Image.open(f).verify();html+=f'<a href="{p.name}/{f.name}"><img loading="lazy" src="{p.name}/{f.name}"></a>'
    (M/'index.html').write_text(html,encoding='utf8')
