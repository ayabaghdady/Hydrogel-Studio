"""Build native-field comparison sheets and physically scaled 3D views."""
from p3_full import *
from phys_volume import volume_slice
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
def wait(k,z):
    for _ in range(600):
        if (loc(k,z)/'done.json').exists():return
        time.sleep(3)
    raise RuntimeError((k,z))
def panel(t):
    k=t['key'];z=t['z'];m=cat[k];wait(k,z)
    p=loc(k,z);st=stack(m,z)
    pre=signal(st,m)['pre']
    h,w=st.shape[1:];size=768;ht=round(h*size/w)
    out=Image.new('RGB',(size*4,(ht+54)*3),'#112334');pen=ImageDraw.Draw(out)
    def add(i,name,img):
        xy=(i%4*size,i//4*(ht+54))
        pen.text((xy[0]+10,xy[1]+9),name,font_size=26,fill='white')
        if isinstance(img,np.ndarray):img=Image.fromarray(img)
        out.paste(img.resize((size,ht),Image.Resampling.LANCZOS),(xy[0],xy[1]+54))
    def gray(a):
        l,u=np.percentile(a,[.05,99.95]);return np.uint8(np.clip((a.astype('f')-l)*255/max(u-l,1e-10),0,255))
    g=gray(st[len(st)//2]);rgb=np.repeat(g[...,None],3,axis=-1)
    add(0,k+'  Z'+str(z)+' | Native',g);add(1,'Local contrast' if m.Z==1 else 'Central plane | Gaussian',gray(pre))
    for i,method in enumerate(['Sobel','Canny','Otsu','Watershed']):
        add(i+2,method,Image.open(old/f'{k}_{method}.jpg'))
    add(6,'02 | Persistent',Image.open(old/'provisional725'/k/p.name/'overlay.jpg'))
    add(7,'03 | Evidence tested',Image.open(p/'overlay.jpg'))
    mask=np.array(Image.open(p/'mask.png'))
    labels=np.load(p/'geometry.npz')['labels']
    ob=pd.read_csv(p/'objects.csv')
    palette=np.random.default_rng(16).integers(50,252,(int(labels.max())+1,3),dtype='B')
    inst=rgb//3;inst[mask==1]=palette[labels[mask==1]]
    im=Image.fromarray(inst);draw=ImageDraw.Draw(im)
    ell=rgb.copy();cont=rgb.copy()
    for r in ob.itertuples():
        if np.isfinite(r.x_px+r.y_px):
            draw.text((r.x_px,r.y_px),str(r.id),anchor='mm',font_size=32,stroke_width=2,stroke_fill='black',fill='white')
            cv2.ellipse(ell,(round(r.x_px),round(r.y_px)),(round(r.a/m.dx),round(r.b/m.dx)),float(np.nan_to_num(r.angle_deg)),0,360,(255,193,44),3)
    cont[cv2.dilate(core.surface(mask==1).astype('B'),np.ones((3,3),'B'))>0]=[0,255,177]
    add(8,'Section IDs',im);add(9,'Closed boundaries',cont);add(10,'Least-squares ellipses',ell)
    amb=rgb.copy()
    for value,color in [(2,[255,95,53]),(3,[153,101,236])]:
        amb[mask==value]=amb[mask==value]*.46+np.array(color)*.54
    add(11,'Orange unresolved | violet open',amb)
    out.save(R/(k+'_panel.jpg'),quality=94)
    print('panel',k,flush=True)
def clouds():
    fig=plt.figure(figsize=(19,13),layout='constrained')
    for row,k in enumerate(list(cat)[2:]):
        m=cat[k];folder=old/'provisional3D'/k
        c=pd.read_csv(folder/'components.csv.gz')
        closed=np.r_[False,c.status.eq('enclosed_candidate').values]
        big=int(c.loc[c.voxels.idxmax(),'volume_id'])
        sets=[[] for _ in range(4)]
        rng=np.random.default_rng(42)
        for z in range(m.Z):
            wait(k,z)
            l=volume_slice(k,z)
            state=np.array(Image.open(loc(k,z)/'mask.png'))
            # Stratified per-slice sampling for display only.
            for j,b in enumerate([state==1,closed[l],(l==big)&(state!=3),(state==2)|((l>0)&~closed[l]&(state==3))]):
                idx=np.flatnonzero(b)
                if len(idx):
                    y,x=np.divmod(rng.choice(idx,min(200,len(idx)),replace=False),m.X)
                    sets[j].append(np.column_stack([x*m.dx,y*m.dy,np.full(len(x),z*m.dz),l[y,x]]))
        for j,(title,color) in enumerate(zip(['03 sections (2.5D)','02 enclosed IDs (3D)','Dominant network inside XY enclosures','Unresolved or open'],['#047e91',None,'#a95916','#8c52a7'])):
            ax=fig.add_subplot(3,4,4*row+j+1,projection='3d')
            dims=[m.X*m.dx,m.Y*m.dy,m.Z*m.dz]
            if sets[j]:
                a=np.concatenate(sets[j])
                colors=color if color else plt.cm.tab20((a[:,3].astype(int)%20)/20.)
                ax.scatter(*a[:,:3].T,c=colors,s=.55,alpha=.33,linewidth=0)
                if j==1:
                    for i in c[closed[1:]].nlargest(3,'voxels').volume_id:
                        q=a[a[:,3]==i]
                        if len(q):ax.text(*q[0,:3],str(i),fontsize=8)
            ax.set(xlim=(0,dims[0]),ylim=(dims[1],0),zlim=(0,dims[2]),xlabel='X µm',ylabel='Y µm',zlabel='Z µm')
            ax.set_box_aspect(dims);ax.set_title(k+' / '+title,fontsize=10)
        print('clouds',k,big,flush=True)
    fig.savefig(R/'volumes.png',dpi=145)
if __name__=='__main__':
    with ThreadPoolExecutor(2) as pool:
        future=pool.submit(clouds)
        for t in fields:panel(t)
        future.result()
    sheet=Image.new('RGB',(1536,5*414),'#112334')
    for i,t in enumerate(fields):
        im=Image.open(R/(t['key']+'_panel.jpg'))
        for j,index in enumerate([0,6,7,8]):
            w,h=im.width//4,im.height//3;x=index%4*w;y=index//4*h
            tile=im.crop((x,y,x+w,y+h));tile.thumbnail((384,414))
            sheet.paste(tile,(384*j,414*i))
    sheet.save(R/'methods.png')
