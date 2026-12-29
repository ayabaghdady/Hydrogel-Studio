"""Scientific figures for review. No access to expert label files by analysis."""
from p2_wide import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from skimage.measure import marching_cubes
from skimage.color import label2rgb
from IPython.display import display,Image
import tifffile

def norm(a):
    lo,hi=np.percentile(a,[.5,99.5])
    return np.clip((a.astype('f')-lo)/max(1,hi-lo),0,1)

def rgb(a):
    return np.repeat(norm(a)[...,None],3,axis=-1)

def show(fig,p):
    p.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(p,dpi=116,bbox_inches='tight')
    plt.close(fig)


def template(a,sp,loc):
    dest=D/'expert'/f'{a.ndim}D'/loc['key']
    dest.mkdir(parents=True,exist_ok=True)
    metadata={'axes':'ZYX' if a.ndim==3 else 'YX','unit':'um'}
    if a.ndim==3:metadata['spacing']=sp[0]
    for name in ['native','classes','body_ids']:
        p=dest/(name+'.tif')
        if p.exists():continue
        arr={'native':a,'classes':np.full(a.shape,255,'uint8'),'body_ids':np.zeros(a.shape,'uint32')}[name]
        with p.open('xb') as f:
            tifffile.imwrite(f,arr,compression='deflate',metadata=metadata,photometric='minisblack',
                             resolution=(10000/sp[-1],10000/sp[-2]),resolutionunit='CENTIMETER')
    p=dest/'registration.json'
    if not p.exists():p.write_text(json.dumps({**loc,'shape':a.shape,'spacing_um':sp,'status':'UNREVIEWED'},indent=2))

def panel2(method,d,m):
    src=bundle(method,d)/'2D'/m.key
    dest=src/'panel.png'
    if dest.exists():return dest
    a,sp,loc=field(m,2);template(a,sp,loc)
    f,ax=plt.subplots(2,3,figsize=(13,9),layout='constrained')
    f.suptitle(f'{method}   /   {m.key}   Z{loc["z"]}   •   original XY origin ({loc["x"]}, {loc["y"]})')
    with np.load(src/'review.npz') as data:
        raw=rgb(a)
        over=raw.copy()
        over[data['edge']]=[0,1,.95]
        over[data['added']]=[1,.26,.06]
        cls=np.zeros_like(raw)+[.11,.22,.38]
        cls[data['wall']]=[.87,.93,.91]
        cls[data['region']]=[.98,.70,.23]
        unc=raw*.55
        unc[data['uncertain']]=[.51,.35,.64]
        unc[data['bridge_sensitive']]=[1,.42,.1]
        lab=data['labels']
        labels=label2rgb(lab,image=norm(a),bg_label=0,alpha=.64,bg_color=(0,0,0))
        for i,sl in enumerate(nd.find_objects(lab),1):
            if sl and i<=35:
                yy,xx=np.where(lab[sl]==i)
                k=np.argmin((yy-yy.mean())**2+(xx-xx.mean())**2)
                ax[1,0].text(xx[k]+sl[1].start,yy[k]+sl[0].start,str(i),color='white',ha='center',fontsize=7)
        with np.load(d/'2D'/m.key/'inverse.npz') as inv:
            alt=raw*.65;alt[inv['region']]=[.94,.48,.48]
        views=[raw,over,cls,labels,unc,alt]
        for b,img,title in zip(ax.flat,views,['Native • unfiltered','Cyan evidence / orange repair','Light barrier / gold enclosed / blue unresolved',
              f'{lab.max()} candidate IDs • first 35 numbered','Purple uncertain / orange closure-sensitive','Alternative dark barrier • pilot A enclosures']):
            b.imshow(img);b.set_title(title,fontsize=10);b.axis('off')
    show(f,dest)
    return dest

def panel3(method,d,m):
    src=bundle(method,d)/'3D'/m.key
    dest=src/'panel.png'
    if dest.exists():return dest
    a,sp,loc=field(m,3);template(a,sp,loc)
    with np.load(src/'review.npz') as data:
        wall=data['wall'];added=data['added'];labels=data['labels']
    z=len(a)//2
    y=int(a[z].std(axis=1).argmax());x=int(a[z].std(axis=0).argmax())
    fig=plt.figure(figsize=(13,7),layout='constrained')
    grid=fig.add_gridspec(3,3,height_ratios=[2,1,1])
    fig.suptitle(f'{method}   /   {m.key}    Z{loc["first"]}–{loc["last"]}   •   XY native pixels, Z expanded in cuts')
    for row,(name,sl) in enumerate([('XY',np.s_[z]),('XZ',np.s_[:,y,:]),('YZ',np.s_[:,:,x])]):
        im=rgb(a[sl]);ov=im*.7
        ov[wall[sl]]=[.08,.82,.79];ov[added[sl]]=[1,.39,.01]
        ov[labels[sl]>0]=[1,.74,.1]
        for j,img in enumerate([im,ov]):
            b=fig.add_subplot(grid[row,j])
            b.imshow(img,interpolation='nearest',aspect='auto' if row else 'equal')
            if row==0:
                b.axhline(y,color='yellow',lw=.6);b.axvline(x,color='magenta',lw=.6)
            b.set_title(name+('  native' if j==0 else '  barrier / repair / candidate'),fontsize=10)
            b.tick_params(labelsize=7)
    b=fig.add_subplot(grid[:,2],projection='3d')
    # Block-averaged display mesh. Quantitative arrays remain native.
    h=wall.shape[1]//4
    frac=wall.reshape(len(wall),h,4,h,4).mean((2,4))
    if frac.min()<.5<frac.max():
        verts,faces,_,_=marching_cubes(frac,.5,spacing=(sp[0],4*sp[1],4*sp[2]),step_size=2)
        b.plot_trisurf(verts[:,2],verts[:,1],verts[:,0],triangles=faces,color='#28b7ab',lw=0,antialiased=False)
    b.set_box_aspect((1,1,.55));b.view_init(29,-55)
    b.set(xlabel='X µm',ylabel='Y µm',zlabel='Z µm',title='3D barrier hypothesis\nDisplay mesh • Z exaggerated')
    show(fig,dest)
    return dest

def extras(method,d):
    e=extra_dir(method,d)
    dest=e/'additional.png'
    if dest.exists():return dest
    f,ax=plt.subplots(1,3,figsize=(14,5),layout='constrained')
    for b,m in zip(ax,catalog().iloc[2:].itertuples()):
        if m.key=='C3_AF555':
            a=v.read_one(m,m.Z//2);p=e/'context.npz'
        else:a,_,_=wide_input(m);a=a[4];p=e/'wide'/(m.key+'.npz')
        with np.load(p) as data:
            use=lambda n:data[n] if m.key=='C3_AF555' else data[n][4]
            im=rgb(a)*.75
            im[use('wall')]=[.05,.75,.73]
            im[use('labels')>0]=[.97,.64,.18]
            if m.key!='C3_AF555':im[use('partial')]=[.81,.42,.98]
        b.imshow(im);b.axis('off');b.set_title(m.key+(' • full XY' if m.key=='C3_AF555' else ' • wider slab, central XY'))
    f.suptitle(method+'   /   context sensitivity    •    teal barrier, purple partial, gold enclosed')
    show(f,dest)
    return dest

def phantom_plot(method,d):
    path=d/'phantoms.png'
    if path.exists():return path
    f,axes=plt.subplots(3,6,figsize=(14,7),layout='constrained')
    for j,shape in enumerate(shapes):
        a,t,_=phantom(shape,'base')
        axes[0,j].imshow(a,cmap='gray');axes[0,j].set_title(shape)
        axes[1,j].imshow(label2rgb(t,bg_label=0))
        with np.load(d/'trials'/('2D_'+shape+'.npz')) as file:
            axes[2,j].imshow(label2rgb(file['labels'],bg_label=0))
        for b in axes[:,j]:b.set_xticks([]);b.set_yticks([])
    for b,title in zip(axes[:,0],['Signal','Known IDs','Predicted IDs']):b.set_ylabel(title)
    f.suptitle(method+'   /   controlled synthetic shells • pilot A')
    show(f,path)
    return path

def figures(method,d,render=True):
    paths=[phantom_plot(method,d)]
    for m in catalog().itertuples():
        paths.append(panel2(method,d,m))
        if m.Z>1:paths.append(panel3(method,d,m))
    paths.append(extras(method,d))
    if render:
        for path in paths:display(Image(filename=str(path),width=1040))
    return paths

if __name__=='__main__':
    for method in sys.argv[1:] or methods:
        print(method,flush=True)
        figures(method,begin(method),False)

