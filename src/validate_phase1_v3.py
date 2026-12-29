"""Reproduce the Phase 1 tile and volume tests. Write only to validation/."""
import sys, hashlib, base64, json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import nbformat, numpy as np, pandas as pd, cv2
from scipy import ndimage as ndi
import phase1_v3 as v
R=v.ROOT
D=v.OUT
P=D/'preprocessing'
V=D/'validation'
V.mkdir(exist_ok=True)
cat=v.catalog()
def table(name):return pd.read_csv(P/(name+'.csv'),float_precision='round_trip')
locs,fil,vol=map(table,['tiles','filters','volumes'])
checks=[]; pars=[]; pts=[]; orth=[]
for name in ['exploration','preprocessing']:
    env=json.loads((D/name/'runtime.json').read_text())
    for f in [v.CFG,Path(v.__file__)]:
        assert hashlib.sha256(f.read_bytes()).hexdigest()==env['hashes'][f.name]
images={hashlib.sha256(p.read_bytes()).digest():p.name for folder in [P,D/'exploration'] for p in folder.glob('*.png')}
seen=[]
for f in sorted((R/'notebooks').glob('*_V3.ipynb')):
    n=nbformat.read(f,4)
    nbformat.validate(n)
    for i,c in enumerate(n.cells,1):
        if c.cell_type=='markdown':
            checks.append([f.name,i,c.source.splitlines()[0],0,0,''])
            continue
        assert c.execution_count and all(o.output_type!='error' for o in c.outputs)
        out=[o.get('data',{}) for o in c.outputs]
        found=[images.get(hashlib.sha256(base64.b64decode(o['image/png'])).digest(),'display preview') for o in out if 'image/png' in o]
        seen.extend(x for x in found if x!='display preview')
        checks.append([f.name,i,c.execution_count,sum('<table' in o.get('text/html','') for o in out),len(found),' | '.join(found)])
assert sorted(seen)==sorted(images.values())
pd.DataFrame(checks,columns=['notebook','cell','execution_or_heading','tables','images','matched_png']).to_csv(V/'notebooks.csv',index=False)
def save(fig,file):
    fig.savefig(V/(file+'.png'),dpi=120,bbox_inches='tight')
    plt.close(fig)
def work(m):
    key=m.key
    for t in locs[locs.key==key].itertuples():
        z=t.z
        a=v.read_one(m,z)
        crop=np.s_[t.y:t.y+t.h,t.x:t.x+t.w]
        raw=a[crop].astype('f')
        bg=cv2.resize(np.load(P/f'{key}_z{z}_review.npz')['tile_p10'].astype('f'),(m.X,m.Y))[crop]
        peaks=v.profiles(raw,1)
        g=fil[(fil.key==key)&(fil.z==z)].set_index('method')
        cand={}
        for name,b,s,k in v.candidates(raw,bg,m,t.sigma1_um,t.noise_scale_dn):
            cand[name]=b
            vals=v.evaluate(raw,b,m,peaks)
            for col,num in vals.items():
                assert np.isclose(num,g.loc[name,col],rtol=1e-5,atol=1e-7,equal_nan=True),(key,z,name,col,num,g.loc[name,col])
        pars.append(dict(key=key,z=z,x=t.x,y=t.y,w=t.w,h=t.h,peak=m.peak,diameter=int(g.loc['Bilateral 1','kernel_or_grid']),
            sigma_um=t.sigma1_um,sigma_px=t.sigma1_um/m.dx,sigma_color_DN=2*t.noise_scale_dn,
            sigma_color_normalized=2*t.noise_scale_dn/m.peak,verified_candidates=len(cand)))
        tag=f'{key}_z{z}'
        lo,hi=np.percentile(raw,[.5,99.5])
        fig,ax=plt.subplots(1,2,figsize=(11,5),layout='constrained')
        for b,n in zip(ax,['Raw','Bilateral 1']):
            b.imshow(cand[n],cmap='gray',vmin=lo,vmax=hi,interpolation='nearest')
            b.set_title(n+'   |   tile pixels')
        fig.suptitle(f'{key}   Z{z}    •    origin ({t.x}, {t.y})    •    window {lo:.0f}–{hi:.0f} DN')
        save(fig,tag+'_pair')
        if z!=m.Z//2:
            fig,ax=plt.subplots(3,4,figsize=(13,10),layout='constrained')
            fig.suptitle(f'{key}   Z{z}    •    shared window, tile pixels')
            for b,(n,img) in zip(ax.flat,cand.items()):
                b.imshow(img,cmap='gray',vmin=lo,vmax=hi)
                b.set_title(n)
            save(fig,tag+'_filters')
        else:
            annotate(m,a)
        print(tag,'12 results verified',flush=True)
    if m.Z>1:volume(m)

def annotate(m,a):
    key=m.key
    z=m.Z//2
    with np.load(P/(key+'_access.npz')) as d:
        sig,hi,edge,edge2=[d[n] for n in ('signal90','signal95','accessible90','accessible95')]
    inside=~sig & ~edge
    y,x=np.indices(a.shape,dtype=np.int32)
    def deep(mask):
        msk=cv2.distanceTransform(mask.astype('uint8'),cv2.DIST_L2,5)
        return np.unravel_index(msk.argmax(),a.shape)
    cy,cx=deep(inside)
    r=(x-cx)**2+(y-cy)**2
    wall=np.unravel_index(np.where(hi,r,100000000).argmin(),a.shape)
    outer=deep(edge & (x>30)&(x<m.X-30)&(y>30)&(y<m.Y-30)&((x<240)|(x>m.X-240)))
    weak=deep((sig & ~hi & edge2)&(r>250**2))
    loc=[(cy,cx),wall,outer,weak]
    colors=['#ffc542','#38e6cc','#669eff','#ff83b1']
    labels=['Enclosed at P90','Strong contrast' if m.channel=='Bright' else 'Bright signal','Frame access','Weaker cue']
    fig=plt.figure(figsize=(13,8),layout='constrained')
    gs=fig.add_gridspec(2,3,width_ratios=[2,1,1])
    main=fig.add_subplot(gs[:,0])
    lo,top=np.percentile(a,[.5,99.5])
    main.imshow(a,cmap='gray',vmin=lo,vmax=top)
    main.set_title(f'{key}   Z{z}    •    native field in pixels')
    for j,((yy,xx),col,n) in enumerate(zip(loc,colors,labels)):
        pts.append([key,z,j+1,n,xx,yy,a[yy,xx],sig[yy,xx],hi[yy,xx],edge[yy,xx],edge2[yy,xx]])
        box=fig.add_subplot(gs[j//2,1+j%2])
        y0,x0=max(0,min(m.Y-300,yy-150)),max(0,min(m.X-300,xx-150))
        box.imshow(a[y0:y0+300,x0:x0+300],extent=[x0-.5,x0+299.5,y0+299.5,y0-.5],cmap='gray',vmin=lo,vmax=top)
        box.scatter(xx,yy,s=200,facecolors='none',edgecolors=col,lw=1.6)
        box.set_title(f'{j+1}   {n}\n({xx}, {yy})',fontsize=11)
        main.annotate(str(j+1),(xx,yy),xytext=((1 if xx<m.X/2 else -1)*42,32 if j%2 else -32),textcoords='offset points',ha='center',va='center',bbox=dict(boxstyle='circle',fc=col,ec='white'),arrowprops=dict(arrowstyle='->',color=col,lw=1.6))
    fig.suptitle('Expert review   /   image cues only, no biological labels')
    save(fig,key+'_points')

def volume(m):
    key=m.key
    g=vol[vol.key==key]
    t=g.iloc[0]
    x,y=int(t.x),int(t.y)
    with v.czifile.CziFile(str(R/m.source)) as c:
        a=np.stack([v.read(c,m,z)[y:y+512,x:x+512].astype('f') for z in range(int(t.z_start),int(t.z_end)+1)])
    line=int(t.row)-y
    col=int(a[8].std(axis=0).argmax())
    fig,ax=plt.subplots(3,3,figsize=(12,8),height_ratios=[2,1,1],layout='constrained')
    fig.suptitle(f'{key}   Z{t.z_start}–{t.z_end}    •    XZ at Y={line+y}    •    YZ at X={col+x}    •    Z expanded')
    for j,u in enumerate(g.itertuples()):
        b=ndi.gaussian_filter(a,(u.sigma_z_planes,u.sigma_xy_px,u.sigma_xy_px)) if j else a
        delta=np.abs(np.diff(b[4:-4,16:-16,16:-16],axis=0)).mean()/m.dz
        assert np.isclose(delta,u.axial_change_dn_um,rtol=1e-5)
        orth.append([key,u.method,x+col,y+line,u.axial_change_dn_um,delta])
        for i,img in enumerate([b[8],b[:,line,:],b[:,:,col]]):
            q=ax[i,j]
            q.imshow(img,cmap='gray',vmin=0,vmax=np.percentile(a,99.5),aspect='auto' if i else 'equal',interpolation='nearest',extent=[0,512*m.dx,8.5*m.dz if i else 512*m.dy,-8.5*m.dz if i else 0])
            q.set_ylabel(['XY • Y µm','XZ • Z µm','YZ • Z µm'][i])
            q.set_xlabel('Y µm' if i==2 else 'X µm')
            if not i:
                q.set_title(['Native','XY Gaussian','XYZ Gaussian'][j])
                q.axhline((line+.5)*m.dy,color='cyan',lw=.6)
                q.axvline((col+.5)*m.dx,color='orange',lw=.6)
    save(fig,key+'_orthogonal')
for m in cat.itertuples():work(m)
pd.DataFrame(pars).to_csv(V/'parameters.csv',index=False)
pd.DataFrame(pts,columns=['key','z','point','cue','x','y','DN','signal90','signal95','access90','access95']).to_csv(V/'points.csv',index=False)
pd.DataFrame(orth,columns=['key','method','x','y','saved','repeated']).to_csv(V/'orthogonal.csv',index=False)
print('PASS')

