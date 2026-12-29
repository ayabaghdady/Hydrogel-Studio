"""Phase 1 only. Native counts in memory, calibrated diagnostics on disk."""
from pathlib import Path
import json, hashlib, sys, importlib.metadata as md
from xml.etree import ElementTree as ET
import czifile, numpy as np, pandas as pd
import matplotlib.pyplot as plt
from scipy import ndimage as ndi, signal
import cv2
from IPython.display import display

ROOT = Path(__file__).resolve().parents[1]
CFG = ROOT/'configs/phase1_v3.json'
SPEC = json.loads(CFG.read_text(encoding='utf-8-sig'))
OUT = ROOT/'results/phase1_v3'


def start(stage):
    dest = OUT/stage
    dest.mkdir(exist_ok=True, parents=True)
    env = dict(python=sys.version, interpreter=sys.executable,
               packages={k:md.version(k) for k in ['numpy','scipy','czifile','matplotlib','pandas']},
               opencv=cv2.__version__, hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest()
               for p in (CFG,Path(__file__))})
    (dest/'runtime.json').write_text(json.dumps(env,indent=2))
    return dest


def catalog():
    rows = []
    paths = sorted((ROOT/'data/raw').glob('*/*.czi'))
    assert len(paths)==len(SPEC) and {f.parent.name for f in paths}==set(SPEC)
    for f in paths:
        name = f.parent.name
        spec = SPEC[name]
        with czifile.CziFile(str(f)) as c:
            xml = c.metadata()
            r = ET.fromstring(xml)
            im = r.find('.//Information/Image')
            ch = im.findall('Dimensions/Channels/Channel')
            dims = {a:int(im.findtext('Size'+a) or 1) for a in 'XYZCTHS'}
            x,y,z = [dims[a] for a in 'XYZ']
            bits = int(im.findtext('ComponentBitCount'))
            scale = {q.get('Id'):float(q.findtext('Value'))*1e6
                     for q in r.findall('.//Scaling/Items/Distance')}
            assert [x,y,z]==spec['xyz'] and bits==spec['bits']
            assert [v.get('Name') for v in ch]==spec['channels'] and len(ch)==dims['C']
            assert len(c.scenes)==dims['S']==dims['T']==dims['H']==1
            assert np.allclose([scale.get(a,np.nan) for a in 'XYZ'],
                               np.array(spec['spacing_um'],float),equal_nan=True)
            assert scale['X']==scale['Y'] and im.findtext('PixelType')=='Gray16'
            keys = []
            for e in c.filtered_subblock_directory:
                size = dict(zip(e.dims,e.shape))
                pos = dict(zip(e.dims,e.start))
                assert size['X']==x and size['Y']==y and np.prod(e.shape)==x*y
                assert e.dtype==np.dtype('uint16') and e.shape==e.stored_shape
                keys.append((pos.get('C',0),pos.get('Z',0)))
            assert sorted(keys)==[(i,j) for i in range(len(ch)) for j in range(z)]
            obj = r.find('.//Objectives/Objective')
            for i,v in enumerate(ch):
                rows.append(dict(key=spec['id']+'_'+v.get('Name'),config=name,C=i,
                    channel=v.get('Name'),mode=v.findtext('ContrastMethod'),
                    acquisition=v.findtext('AcquisitionMode'),objective=obj.get('Name'),
                    NA=float(obj.findtext('LensNA')),date=im.findtext('AcquisitionDateAndTime'),
                    X=x,Y=y,Z=z,T=dims['T'],channels=len(ch),axes=''.join(e.dims),
                    dtype=str(e.dtype),bits=bits,peak=2**bits-1,dx=scale['X'],dy=scale['Y'],
                    dz=scale.get('Z'),span_um=(z-1)*scale['Z'] if z>1 else None,
                    source=str(f.relative_to(ROOT)),bytes=f.stat().st_size,
                    xml_sha256=hashlib.sha256(xml.encode()).hexdigest()))
    return pd.DataFrame(rows)


def read(c,m,z):
    a = c.asarray(**({'C':int(m.C)} if m.Z==1 else {'Z':int(z)})).squeeze()
    assert a.shape==(m.Y,m.X) and a.dtype==np.uint16 and a.max()<=m.peak
    a.setflags(write=False)
    return a


def save(fig,d,name):
    fig.tight_layout()
    fig.savefig(d/(name+'.png'),dpi=120)
    plt.close(fig)
    from IPython.display import Image
    display(Image(filename=str(d/(name+'.png')),width=int(fig.get_figwidth()*85)))
    fig.clear()


def explore(cat):
    d = start('exploration')
    cat.to_csv(d/'acquisition.csv',index=False)
    records, hist = [], {}
    for m in cat.itertuples():
        counts = np.zeros(m.peak+1,np.int64)
        levels = np.arange(len(counts),dtype=float)
        with czifile.CziFile(str(ROOT/m.source)) as c:
            for z in range(m.Z):
                a = read(c,m,z)
                h = np.bincount(a.ravel(),minlength=len(counts))
                counts += h
                q = np.searchsorted(h.cumsum(),np.ceil(a.size*np.array([.01,.5,.99,.995])))
                u = (h*levels).sum()/a.size
                sd = np.sqrt((h*(levels-u)**2).sum()/a.size)
                # Full-plane histogram. Neighbor differences sampled at a fixed stride.
                dif = a[::4,1::4].astype('f')-a[::4,::4]
                records.append(dict(key=m.key,z=z,depth_um=z*m.dz if m.Z>1 else 0,
                    minimum=h.nonzero()[0][0],maximum=h.nonzero()[0][-1],mean=u,std=sd,
                    p01=q[0],median=q[1],p99=q[2],p995=q[3],contrast=q[2]-q[0],
                    saturation_pct=100*h[-1]/a.size,zero_pct=100*h[0]/a.size,
                    detail=np.sqrt(np.mean(dif**2))/max(1,q[2]-q[0])))
        assert counts.sum()==m.X*m.Y*m.Z
        hist[m.key]=counts
        print(m.key,m.Z,'planes checked',flush=True)
    np.savez_compressed(d/'native_histograms.npz',**hist)
    df = pd.DataFrame(records)
    assert len(df)==cat.Z.sum() and not df.duplicated(['key','z']).any()
    df.to_csv(d/'planes.csv',index=False)
    return df,hist


def views(cat,df,hist):
    d = OUT/'exploration'
    for m in cat.itertuples():
        g = df[df.key==m.key]
        fig,ax = plt.subplots(2,3,figsize=(12,6))
        fig.suptitle(m.key+'   |   Native counts, shared display window across Z')
        lo,hi = g.p01.min(),g.p995.max()
        zs = [0,m.Z//2,m.Z-1] if m.Z>1 else [0]
        with czifile.CziFile(str(ROOT/m.source)) as c:
            for b,z in zip(ax[0],zs):
                b.imshow(read(c,m,z),cmap='gray',vmin=lo,vmax=hi,
                         extent=(0,m.X*m.dx,m.Y*m.dy,0))
                b.set_title(f'Z {z}  |  XY in µm')
        h = hist[m.key]
        ax[1,0].semilogy(np.linspace(0,m.peak,256),h.reshape(256,-1).sum(1))
        ax[1,0].set_title('All pixels • histogram (counts)')
        if m.Z==1:
            a = read_one(m,0)
            for b,t in zip(ax[0,1:],[0,1]):
                b.plot(np.arange(a.shape[1-t])*m.dx,a.mean(axis=t))
                b.set_title(('Column' if t==0 else 'Row')+' mean vs µm')
            for b in ax[1,1:]: b.axis('off')
            ax[1,1].text(0,.5,g[['mean','contrast','saturation_pct','detail']].T.round(4).to_string())
        else:
            for b,cols in zip(ax[1,1:],[['mean','std','contrast'],['saturation_pct','zero_pct','detail']]):
                for col in cols:b.plot(g.depth_um,g[col],label=col)
                b.set_xlabel('Relative depth (µm)')
                if 'detail' in cols:b.set_yscale('symlog',linthresh=.001)
                b.legend(fontsize=8)
        save(fig,d,m.key)


def read_one(m,z):
    with czifile.CziFile(str(ROOT/m.source)) as c:return read(c,m,z)

def fields(a):
    # Equal-area tiles in a 4 x 4 grid (both native frame sizes divide exactly).
    h,w=a.shape
    return a.reshape(4,h//4,4,w//4).transpose(0,2,1,3)


def plane_review(a,m,z,d,draw):
    tiles=fields(a)
    low,mid,high=np.percentile(tiles,[10,50,99],axis=(2,3))
    strength=high-low
    # Screen local signal support. No dark pixel is identified as a pore.
    target=np.median(strength)
    i,j=np.unravel_index(abs(strength-target).argmin(),strength.shape)
    h,w=tiles.shape[-2:]
    y,x=i*h,j*w
    loc=dict(key=m.key,z=z,y=y,x=x,h=h,w=w)
    def expand(v):return cv2.resize(v.astype('f'),(m.X,m.Y),interpolation=cv2.INTER_LINEAR)
    bg=expand(low)
    res=a.astype('f')-bg
    # Brightfield has two-sided local deviations.
    if m.C==0 and m.Z==1:res=abs(a.astype('f')-expand(mid))
    cuts=np.percentile(res,[90,99])
    support=res>cuts[0]
    strong=res>cuts[1]
    uncertainty=support & ~strong
    # coarse candidate envelope = tiles with above-median local contrast
    env=np.repeat(np.repeat(strength>=target,h,axis=0),w,axis=1)
    np.savez_compressed(d/f'{m.key}_z{z}_review.npz',candidate_envelope=env,
                        signal=support,weak_band=uncertainty,strong=strong,
                        tile_p10=low,tile_p50=mid,tile_p99=high)
    loc.update(bg_range=float(np.ptp(low)),contrast_tile=float(strength[i,j]),
               signal_p90=cuts[0],signal_p99=cuts[1])
    if draw:
        fig,ax=plt.subplots(1,3,figsize=(13,4))
        fig.suptitle(f'{m.key}   Z {z}   |   review only • native pixel coordinates')
        g=np.clip((a.astype('f')-a.min())/max(1,np.percentile(a,99.5)-int(a.min())),0,1)
        ax[0].imshow(g,cmap='gray')
        ax[0].add_patch(plt.Rectangle((x,y),w,h,fill=False,color='cyan'))
        ax[0].set_title('Native • selected tile')
        p=ax[1].imshow(bg,cmap='viridis')
        fig.colorbar(p,ax=ax[1],shrink=.6)
        ax[1].set_title('Interpolated tile P10 (counts)')
        rgb=np.repeat(g[...,None],3,axis=-1)
        rgb[uncertainty]=[1,.65,0]
        rgb[strong]=[0,1,1]
        ax[2].imshow(rgb)
        ax[2].contour(env,levels=[.5],colors='magenta',linewidths=.8)
        ax[2].set_title('Amber weak • cyan strong • pink envelope')
        save(fig,d,f'{m.key}_z{z}_support')
    return loc,tiles[i,j].astype('f'),bg[y:y+h,x:x+w]


def noise(a):
    # Robust high-frequency scale from disjoint 2x2 diagonal differences.
    b=a[::2,::2]-a[1::2,::2]-a[::2,1::2]+a[1::2,1::2]
    return float(np.median(abs(b-np.median(b)))/1.34898)


def profiles(a,sigma):
    p=ndi.gaussian_filter1d(a[::16],sigma,axis=1)
    peaks=[]
    for i,row in enumerate(p):
        ix,v=signal.find_peaks(row,prominence=max(1,3*noise(a[i*16:i*16+16])),width=2)
        peaks.extend((i*16,int(x),float(w),float(t)) for x,w,t in
                     zip(ix,v['widths'],v['prominences']))
    return peaks


def compare_peaks(raw,b):
    # Match each original local maximum to a nearby output maximum on the same scanline.
    if not raw:return [np.nan]*3
    q=np.median([p[3] for p in raw])
    weak=[]; widths=[]; shifts=[]
    for y in sorted(set(p[0] for p in raw)):
        line=ndi.gaussian_filter1d(b[y],1)
        ix,v=signal.find_peaks(line,prominence=0,width=0)
        used=set()
        for _,x,w,p in sorted((p for p in raw if p[0]==y),key=lambda p:-p[3]):
            js=np.flatnonzero((abs(ix-x)<=w/2)&(v['prominences']>=p/2))
            j=next((k for k in sorted(js,key=lambda k:abs(ix[k]-x)) if k not in used),None)
            if p<=q:weak.append(j is not None)
            if j is not None:
                used.add(j)
                widths.append(abs(v['widths'][j]-w))
                shifts.append(abs(ix[j]-x))
    return [np.mean(weak),np.median(widths) if widths else np.nan,
            np.median(shifts) if shifts else np.nan]


def topology(a):
    # Threshold sweep in rank space for sensitivity only.
    out={}
    for q in (90,95,99):
        mask=a>np.percentile(a,q)
        n=ndi.label(mask,np.ones((3,3)))[1]
        cc,k=ndi.label(~mask)
        border=np.unique(np.r_[cc[0],cc[-1],cc[:,0],cc[:,-1]])
        out[f'clusters{q}']=n
        out[f'enclosed{q}']=k-np.count_nonzero(border)
    return out


def candidates(a,bg,m,scale,ns):
    yield 'Raw',a,0,1
    corrected=np.clip(a-bg+np.median(bg),0,m.peak)
    yield 'P10 additive',corrected,0,1
    # CLAHE accepts uint16. Map the native ceiling to full range reversibly up to rounding.
    u=np.rint(a*(65535/m.peak)).astype('uint16')
    for grid in [4,8]:
        out=cv2.createCLAHE(clipLimit=2.,tileGridSize=(grid,grid)).apply(u)
        yield f'CLAHE {grid}',out.astype('f')*(m.peak/65535),0,grid
    for level in [1,2]:
        s=scale*level/m.dx
        # Odd box approximating a Gaussian of the same variance.
        k=max(3,2*round((np.sqrt(12*s*s+1)-1)/2)+1)
        yield f'Average {level}',ndi.uniform_filter(a,k),s*m.dx,k
        yield f'Gaussian {level}',ndi.gaussian_filter(a,s),s*m.dx,0
        yield f'Median {level}',cv2.medianBlur(a,k) if k<=5 else ndi.median_filter(a,k),s*m.dx,k
        yield f'Bilateral {level}',cv2.bilateralFilter(a/m.peak,k,2*ns/m.peak,s,
                        borderType=cv2.BORDER_REFLECT)*m.peak,s*m.dx,k


def evaluate(a,b,m,raw):
    assert a.shape==b.shape and np.isfinite(b).all() and b.min()>=-.01 and b.max()<=m.peak+.01
    weak,width,shift=compare_peaks(raw,b)
    mse=np.mean((a.astype(float)-b)**2)
    return dict(noise_dn=noise(b),psnr_db=10*np.log10(m.peak**2/mse) if mse else np.inf,
                weak_fraction=weak,width_median_abs_um=width*m.dx,shift_um=shift*m.dx,
                clipping_pct=100*np.mean((b<=0)|(b>=m.peak)),**topology(b))


def panels(a,images,m,loc,raw,d):
    fig,ax=plt.subplots(3,4,figsize=(13,10))
    lo,hi=np.percentile(a,[.5,99.5])
    tag=f"{m.key}_z{loc['z']}"
    fig.suptitle(tag+'   |   fixed native window • axes in µm from tile origin')
    for b,(name,v) in zip(ax.flat,images.items()):
        b.imshow(v,cmap='gray',vmin=lo,vmax=hi,extent=(0,a.shape[1]*m.dx,a.shape[0]*m.dy,0))
        b.set_title(name)
    save(fig,d,tag+'_filters')
    y=max(raw,key=lambda p:p[3])[0] if raw else len(a)//2
    fig,axes=plt.subplots(1,3,figsize=(14,4))
    axes[0].imshow(a,cmap='gray',vmin=lo,vmax=hi)
    axes[0].axhline(y,color='cyan')
    axes[0].set_title(f"Native row {y+loc['y']} • x offset {loc['x']}")
    for name in ['Raw','Gaussian 1','Median 1','Bilateral 1','P10 additive','CLAHE 4']:
        b=images[name]
        axes[1].plot(np.arange(len(b[y]))*m.dx,b[y],label=name,lw=1)
        axes[2].hist(b.ravel(),bins=100,range=(0,m.peak),histtype='step',log=True)
    axes[1].set_title('Counts vs lateral distance (µm)')
    axes[1].legend(fontsize=7)
    axes[2].set_title('Histogram • native counts')
    save(fig,d,tag+'_profile')


def process(cat):
    d=start('preprocessing')
    rows=[]; rois=[]
    for m in cat.itertuples():
        mid=m.Z//2
        with czifile.CziFile(str(ROOT/m.source)) as c:
            zs=sorted(set([m.Z//10,mid,m.Z-1-m.Z//10]))
            data=[plane_review(read(c,m,z),m,z,d,z==mid) for z in zs]
        pp=[profiles(a,1) for _,a,_ in data]
        widths=[p[2]*m.dx for raw in pp for p in raw]
        assert widths, m.key
        width=np.median(widths)
        scale=max(m.dx/np.sqrt(2),width/6)
        for (loc,a,bg),raw in zip(data,pp):
            ns=max(1.,noise(a))
            loc.update(width_pool_um=width,sigma1_um=scale,noise_scale_dn=ns,n_profiles=len(raw))
            rois.append(loc)
            images={}
            for name,b,s,k in candidates(a,bg,m,scale,ns):
                images[name]=b
                rows.append(dict(key=m.key,z=loc['z'],method=name,target_sigma_um=s,
                                 kernel_or_grid=k,**evaluate(a,b,m,raw)))
            if loc['z']==mid:panels(a,images,m,loc,raw,d)
            print(m.key,loc['z'],'checked',len(raw),'profile peaks',flush=True)
    locs,metrics=pd.DataFrame(rois),pd.DataFrame(rows)
    assert len(locs)==11 and len(metrics)==132
    locs.to_csv(d/'tiles.csv',index=False)
    metrics.to_csv(d/'filters.csv',index=False)
    return locs,metrics

def volumes(cat,locs):
    d=OUT/'preprocessing'
    rows=[]
    for m in cat.itertuples():
        if m.Z==1:continue
        z=m.Z//2
        loc=locs[(locs.key==m.key)&(locs.z==z)].iloc[0]
        y,x=int(loc.y),int(loc.x)
        # 17 consecutive planes; native tile, no interpolation in Z.
        with czifile.CziFile(str(ROOT/m.source)) as c:
            a=np.stack([read(c,m,j)[y:y+512,x:x+512].astype('f') for j in range(z-8,z+9)])
        fig,ax=plt.subplots(2,3,figsize=(13,6))
        fig.suptitle(f'{m.key}   |   Z {z-8}–{z+8} • XY and XZ, common intensity window')
        vmax=np.percentile(a,99.5)
        # Use the same row for all XZ views.
        line=int(np.argmax(a[8].std(axis=1)))
        s=loc.sigma1_um
        for col,(label,sz,sy) in enumerate([('Native',0,0),('XY',0,s/m.dx),('XYZ',s/m.dz,s/m.dx)]):
            b=ndi.gaussian_filter(a,(sz,sy,sy)) if sy else a
            assert b.shape==a.shape and np.isfinite(b).all()
            ax[0,col].imshow(b[8],cmap='gray',vmin=0,vmax=vmax)
            ax[0,col].axhline(line,color='cyan',lw=.6)
            ax[0,col].set_title(f'{label}  σZ={sz:.3f} planes')
            ax[1,col].imshow(b[:,line],cmap='gray',vmin=0,vmax=vmax,aspect='auto',
                            extent=(0,512*m.dx,8.5*m.dz,-8.5*m.dz))
            ax[1,col].set(xlabel='X (µm)',ylabel='Relative Z (µm), expanded')
            interior=b[4:-4,16:-16,16:-16]
            rows.append(dict(key=m.key,method=label,z_start=z-8,z_end=z+8,y=y,x=x,row=y+line,
                sigma_xy_px=sy,sigma_z_planes=sz,
                axial_change_dn_um=np.abs(np.diff(interior,axis=0)).mean()/m.dz,
                residual_dn=np.mean(abs(interior-a[4:-4,16:-16,16:-16])),
                noise_dn=noise(b[8]),clusters95=topology(b[8])['clusters95'],
                **dict(zip(['weak_fraction','width_median_abs_um','shift_um'],
                  compare_peaks(profiles(a[8],1),b[8])*np.array([1,m.dx,m.dx])))))
        save(fig,d,m.key+'_volume')
    df=pd.DataFrame(rows)
    df.to_csv(d/'volumes.csv',index=False)
    return df

def review(cat,tiles):
    """Review support and border access on middle planes. No object assignment."""
    d=OUT/'preprocessing'
    rows=[]
    for m in cat.itertuples():
        z=m.Z//2
        a=read_one(m,z).astype('f')
        loc=tiles[(tiles.key==m.key)&(tiles.z==z)].iloc[0]
        s=loc.sigma1_um/m.dx
        sm=cv2.GaussianBlur(a,(0,0),s)
        with np.load(d/f'{m.key}_z{z}_review.npz') as data:
            bg=cv2.resize(data['tile_p10'].astype('f'),(m.X,m.Y))
        if m.channel=='Bright':
            # Shadow and highlight cues are both ambiguous in transmission.
            cue=abs(sm-cv2.GaussianBlur(sm,(0,0),4*s))
        else:
            cue=np.maximum(sm-bg,0)
        # Compare two operational signal thresholds, never a specimen area estimate.
        packs={}
        fig,axes=plt.subplots(1,3,figsize=(14,4.7))
        fig.suptitle(m.key+f'  Z {z}  |  signal vicinity and 2D border access')
        axes[0].imshow(a,cmap='gray',vmin=np.percentile(a,1),vmax=np.percentile(a,99.5))
        axes[0].set_title('Native • x and y in pixels')
        for q,b in zip([90,95],axes[1:]):
            level=np.percentile(cue,q)
            evidence=cue>level
            # Physical distance to cue for provisional wall neighborhood.
            near=ndi.distance_transform_edt(~evidence,sampling=(m.dy,m.dx))<=loc.width_pool_um
            labels,n=ndi.label(~evidence)
            ids=np.unique(np.r_[labels[0],labels[-1],labels[:,0],labels[:,-1]])
            ids=ids[ids>0]
            access=np.isin(labels,ids)
            isolated=(~evidence)&(~access)
            rgb=np.zeros((*a.shape,3),np.uint8)
            rgb[access]=[45,66,100]
            rgb[isolated]=[185,119,42]
            rgb[evidence]=[227,237,239]
            rgb[near & ~ndi.binary_erosion(near)]=[0,255,177]
            b.imshow(rgb,interpolation='nearest')
            b.set_title(f'P{q} • {100*access.mean():.2f}% frame accessible')
            packs[f'neighborhood{q}']=near
            packs[f'accessible{q}']=access
            packs[f'signal{q}']=evidence
            rows.append(dict(key=m.key,z=z,quantile=q,cut_dn=level,
                neighborhood_pct=100*near.mean(),frame_access_pct=100*access.mean(),
                isolated_pct=100*isolated.mean(),signal_pct=100*evidence.mean()))
        np.savez_compressed(d/(m.key+'_access.npz'),**packs)
        save(fig,d,m.key+'_access')
    df=pd.DataFrame(rows)
    df.to_csv(d/'access.csv',index=False)
    return df

