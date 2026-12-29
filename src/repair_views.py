from repair_fields import *
from final_views import rgb0,put,instances
def view(job):
    k,z=job;m=cat[k];st=stack(m,z);a=st[len(st)//2];p=folder(k,z)
    g=rgb0(a);h,w=a.shape
    size=720;ht=round(size*h/w)
    sheet=Image.new('RGB',(size*4,(ht+46)*3),'#112334');draw=ImageDraw.Draw(sheet)
    def show(i,title,b):
        x=i%4*size;y=i//4*(ht+46)
        sheet.paste(Image.fromarray(b).resize((size,ht),Image.Resampling.LANCZOS),(x,y+46))
        draw.text((x+8,y+7),title,font_size=24,fill='white')
    show(0,k+'  Z'+str(z)+'   native',g)
    def overlay(l):
        x=g.copy();x[l>0]=x[l>0]*.5+[6,107,116]
        x[cv2.dilate(core.surface(l>0).astype('B'),np.ones((3,3),'B'))>0]=[255,180,51]
        return x
    for i,name in enumerate(['Otsu','Watershed'],1):
        show(i,name,overlay(np.load(p/(name+'.npz'))['labels']))
    for i,(name,fl) in enumerate([('Physical02',old/'provisional725'/k/p.name.replace(k+'_z','z')),('Frozen adaptive',loc(k,z))],3):
        fl=fl if i==4 else old/'provisional725'/k/f'z{z:04d}'
        show(i,name,overlay(np.array(Image.open(fl/'mask.png'))==1))
    with np.load(p/'full.npz') as data:
        l=data['labels'];state=data['state'];pts=data['points'];n=data['lengths'].astype(int)
    show(5,'Repair | candidate regions',overlay(l))
    pic=g//3;pal=np.random.default_rng(42).integers(45,253,(int(l.max())+1,3),dtype='B')
    pic[l>0]=pal[l[l>0]]
    ell=g.copy();c=g.copy()
    for b in np.split(pts,np.cumsum(n)[:-1]):
        if len(b):cv2.polylines(c,[np.rint(b[:,1:]).astype('int32')],True,(37,245,197),3)
    for r in pd.read_csv(p/'full_objects.csv').itertuples():
        center=round(r.x_px),round(r.y_px)
        cv2.putText(pic,str(r.id),center,cv2.FONT_HERSHEY_SIMPLEX,.85,(255,255,255),2,cv2.LINE_AA)
        cv2.ellipse(ell,center,(round(r.a/m.dx),round(r.b/m.dx)),float(np.nan_to_num(r.angle_deg)),0,360,(255,190,20),3)
    show(6,'Instance IDs',pic);show(7,'Closed contours',c);show(8,'Fitted ellipses',ell)
    pic=g.copy()
    for v,color in [(2,[255,112,21]),(3,[153,117,242])]:pic[state==v]=pic[state==v]*.44+.56*np.array(color)
    show(9,'Orange unresolved | violet frame-connected',pic)
    y=(h-512)//2;x=(w-512)//2
    show(10,'Full context | central 512 px',overlay(l)[y:y+512,x:x+512] if h==w else np.pad(overlay(l)[y:y+512,x:x+512],((0,0),(50,50),(0,0))))
    local=np.load(p/'crop.npz')['labels']
    pic=g[y:y+512,x:x+512].copy();pic[local>0]=[30,230,174]
    show(11,'Crop only | central 512 px',pic if h==w else np.pad(pic,((0,0),(50,50),(0,0))))
    sheet.save(p/'comparison.jpg',quality=95)
    return p.name
def report():
    p=folder('C3_AF555',217)
    with np.load(p/'trace.npz') as f:
        v=f['pre'];trace=[np.log1p(v),f['low'],f['cc']%23,f['distance'],f['cores'],f['frame']]
    data=np.load(p/'full.npz')
    fig,ax=plt.subplots(2,4,figsize=(17,9),layout='constrained')
    for cell,img,name in zip(ax.flat,trace+[data['labels'],data['state']],['Native blur (log)','Low signal','Components','Clearance µm','Marker cores','Open network','Measured IDs','0 wall / 1 body / 2 uncertain / 3 open']):
        cell.imshow(img,cmap='viridis');cell.set_title(name);cell.axis('off')
    fig.savefig(B0/'repair_trace.png',dpi=150)
    d=pd.read_csv(B0/'robustness.csv')
    fig,axes=plt.subplots(2,3,figsize=(15,8),layout='constrained')
    for row,ref in enumerate(['truth','native_stability']):
        for ax,metric in zip(axes[row],['f1','iou','err_total_area']):
            for method,mode in [('Adaptive','auto'),('Repair','raw'),('Repair','median'),('Repair','auto')]:
                a=d[(d.reference==ref)&(d.method==method)&(d['mode']==mode)]
                ax.plot(a.rate,a[metric],marker='o',label=method+' '+mode)
            ax.set_title(ref+' / '+metric);ax.set_xlabel('Impulse %');ax.grid(alpha=.22)
            if metric=='err_total_area':ax.set_yscale('symlog',linthresh=.1)
    axes[0,0].legend(fontsize=8);fig.savefig(B0/'robustness.png',dpi=145)
    html='<meta charset=utf-8><title>Native repair</title><style>body{background:#142439;color:white;font:18px system-ui;margin:4%}a{color:#8cdaca}img{width:100%}</style><h1>Native repair | STOP</h1><a href="REPORT.md">Report</a> · <a href="gates.csv">Quality gates</a><p>Orange uncertain, violet frame-connected. Click to enlarge.</p>'
    for k,z in native_jobs:
        name=folder(k,z).name
        html+=f'<h2>{name}</h2><a href="{name}/comparison.jpg"><img loading="lazy" src="{name}/comparison.jpg"></a>'
    (B0/'index.html').write_text(html,encoding='utf8')
if __name__=='__main__':
    with ProcessPoolExecutor(3) as pool:list(pool.map(view,native_jobs))
    report()
