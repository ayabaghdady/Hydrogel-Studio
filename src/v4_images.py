"""Numbered review questions and independent unlabeled TIFF canvases."""
from v4_review import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import tifffile
def norm(a):
    l,h=np.percentile(a,[1,99.8])
    return np.clip((a.astype(float)-l)/max(h-l,1),0,1)
def render(m):
    a,loc=sample(m,1)
    key=m.key
    out=R/'manual'
    out.mkdir(exist_ok=True)
    for name,pix in [('native',a),('unmarked',np.zeros_like(a))]:
        dest=out/(key+'_'+name+'.tif')
        if not dest.exists():tifffile.imwrite(dest,pix,compression='deflate')
    fig,ax=plt.subplots(2,5,figsize=(17,7))
    im=norm(a)
    for i,tag in enumerate(['V3','V4']):
        ax[i,0].imshow(im,cmap='gray')
        ax[i,0].set_title(tag+'   native   Z '+str(loc['z']))
        for j,method in enumerate(methods,1):
            with np.load(R/f'{key}_{method}_{tag}.npz') as f:
                rgb=np.repeat(im[...,None],3,axis=-1)
                for k,c in [('wall',[1,.3,0]),('region',[0,1,1]),('edge',[1,1,.25])]:
                    rgb[f[k]]=rgb[f[k]]*.45+np.array(c)*.55
                ax[i,j].imshow(rgb)
                ax[i,j].set_title(method+'   IDs '+str(len(np.unique(f['labels'][f['region']]))))
    for u in ax.flat:u.axis('off')
    fig.suptitle(key+'    orange material hypothesis   /   yellow edge   /   cyan enclosed candidate')
    fig.tight_layout();fig.savefig(R/(key+'.png'),dpi=115);plt.close(fig)
    r=segment(a,params[key],'Otsu',factor=locked()['Otsu'])
    smooth=nd.gaussian_filter(im,params[key]['sigma']/m.dx)
    y,x=np.indices(a.shape)
    margin=np.minimum.reduce([y,x,639-y,639-x])
    sets=[r['region'],r['wall'],r['accessible']&(margin<60),r['uncertain']&(smooth>np.percentile(smooth,70)),r['accessible']&(margin>140),r['uncertain']]
    fig,ax=plt.subplots(1,2,figsize=(13,7))
    ax[0].imshow(im,cmap='gray')
    rgb=np.repeat(im[...,None],3,axis=-1)
    for k,c in [('accessible',[.45,.3,.85]),('wall',[1,.45,.05]),('region',[0,1,1])]:
        rgb[r[k]]=rgb[r[k]]*.52+.48*np.array(c)
    ax[1].imshow(rgb)
    ok=margin>22
    rows=[]
    for i,mask in enumerate(sets,1):
        possible=mask&ok
        fallback=not possible.any()
        if fallback:possible=ok&(smooth<np.median(smooth))
        yy,xx=np.unravel_index(nd.distance_transform_edt(possible).argmax(),a.shape)
        ok&=(y-yy)**2+(x-xx)**2>85**2
        for u in ax:
            u.plot(xx,yy,'o',ms=17,mfc='none',mec='white')
            u.text(xx+9,yy-9,str(i),color='white',bbox=dict(facecolor='#193d51',pad=2))
        rows.append(dict(key=key,index=i,native_x=loc['x']+xx,native_y=loc['y']+yy,z=loc['z'],DN=a[yy,xx],fallback=fallback))
    for u,title in zip(ax,['Native contrast stretch','Threshold hypotheses']):
        u.set_title(title);u.axis('off')
    ax[0].plot([25,125],[618,618],lw=3,color='white')
    ax[0].text(25,605,f'{100*m.dx:.1f} µm',color='white',backgroundcolor='black')
    fig.suptitle(key+'    Z '+str(loc['z'])+'    '+('transmitted intensity, polarity unknown' if key=='C1_Bright' else 'fluorescence'))
    fig.tight_layout();fig.savefig(R/(key+'_questions.png'),dpi=125);plt.close(fig)
    return rows
def expert():
    rows=sum([render(m) for m in cat],[])
    df=table('points',rows)
    html='<meta charset=utf-8><style>body{max-width:1100px;margin:auto;font:18px/1.5 system-ui}img{width:100%}</style><h1>Hydrogel review • five native fields</h1><p>Orange denotes high signal, violet a low-signal path to the crop edge and cyan an accepted enclosed candidate. The crop edge can lie inside the specimen. These hypotheses come from V4 Otsu. Numbers mark questions. Check the original TIFF first. Brightfield has no fluorescence interpretation.</p>'
    for m in cat:
        k=m.key
        html+=f'<h2>{k}</h2><img src="{k}_questions.png"><ol>'
        for row,q in zip(df[df.key==k].itertuples(),['Is this a lumen, unilluminated material or background?','Does high intensity define a wall or an optical artifact?','Does the specimen extend beyond the crop here?','Is this intermediate signal material or shading?' if k=='C1_Bright' else 'Is weak fluorescence continuous with the wall, or noise?','Does this path represent an open channel, a field boundary or missing signal?','Should this ambiguous site remain unclassified? What neighboring plane or channel would resolve it?']):
            html+=f'<li>{q} ({row.native_x}, {row.native_y}, Z {row.z}) '+('No separated target of this type. Dark comparison point only.' if row.fallback else '')+'</li>'
        html+='</ol>'
    (R/'expert.html').write_text(html+'<p>Manual folder contains native TIFFs and separate blank masks. Zero means unreviewed. Suggested codes 1 interior, 2 material, 3 exterior, 4 weak material, 5 open path, 6 uncertain. Save edits under a new name.</p>',encoding='utf8')
    checkpoint('expert_done',[R/'expert.html',*R.glob('*questions.png')])
if __name__=='__main__':expert()
