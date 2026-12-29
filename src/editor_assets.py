"""Build offline review assets. Never write into source data or old result folders."""
from review_features import features
from hyb_annotations import decode
from hyb_audit import *
from PIL import Image
import base64,io,shutil
O=ML/'editor_v2'
A=O/'assets'
F=O/'features'
for folder in [A,F]:folder.mkdir(exist_ok=True,parents=True)
def encode(a):
    s=io.BytesIO();Image.fromarray(a).save(s,format='PNG')
    return 'data:image/png;base64,'+base64.b64encode(s.getvalue()).decode()
def coords(a,b):
    # Offset of DsRed relative to inverted, bandpass-filtered Brightfield.
    def band(x):
        x=x.astype('f')
        return nd.gaussian_filter(x,2)-nd.gaussian_filter(x,28)
    a=-band(a);b=band(b)
    rows=[]
    for y in range(0,1024,256):
        for x in range(0,1024,256):
            corr=cv2.matchTemplate(b[y:y+256,x:x+256],a[y+24:y+232,x+24:x+232],cv2.TM_CCOEFF_NORMED)
            j,i=np.unravel_index(corr.argmax(),corr.shape)
            rows.append(dict(x=x,y=y,dx=i-24,dy=j-24,zero=corr[24,24],best=corr[j,i]))
    return rows
def runs(l):
    flat=l.ravel();ends=np.r_[0,np.flatnonzero(np.diff(flat))+1,flat.size]
    return [[int(i),int(j-i),int(flat[i])] for i,j in zip(ends,ends[1:]) if flat[i]]
def label_assets(t,m,stack):
    rec=dict(images={},methods={})
    for i,plane in enumerate(stack):
        a=np.uint8(np.clip((plane.astype(float)-t['lo'])/(t['hi']-t['lo']),0,1)*255)
        rec['images'][i-len(stack)//2]=encode(a)
    with np.load(H/(t['name']+'.npz')) as file:
        assert np.array_equal(file['native'],stack[len(stack)//2])
        for method in core.methods:
            b=file[method+'_barrier'];labels=file[method+'_labels']
            assert np.array_equal(labels>0,file[method+'_enclosed']) and not np.any(b&(labels>0))
            r=runs(labels)
            back=np.zeros(labels.size,'i')
            for pos,n,k in r:back[pos:pos+n]=k
            assert np.array_equal(back,labels.ravel())
            rec['methods'][method]=dict(runs=r,bits=base64.b64encode(np.packbits(b.ravel(),bitorder='little')).decode(),count=int(labels.max()))
    (A/(t['name']+'.js')).write_text('assets['+json.dumps(t['name'])+']='+json.dumps(rec,separators=(',',':'))+';',encoding='utf8')
def build():
    meta=pd.read_csv(ML/'manifest.csv').to_dict('records')
    catalog={m.key:m for m in v.catalog().itertuples()}
    draft=root/'data/annotations/C1_DsRed_0_draft (1).json'
    doc=json.loads(draft.read_text(encoding='utf-8-sig'))
    assert sha(draft)=='b60bf19b0ebf3b11b71d9f43a3222495b32ba1500d83434243a9e546a0d8c07b'
    decode(doc,next(t for t in meta if t['name']==doc['name']))
    rows=[];index=[]
    for j in [0,1]:
        a,b=[tifffile.imread(ML/'native'/f'C1_{k}_{j}.tif') for k in ['Bright','DsRed']]
        pair=[t for t in meta if t['name'] in (f'C1_Bright_{j}',f'C1_DsRed_{j}')]
        assert len({(t['source'],t['x'],t['y'],t['dx'],t['z']) for t in pair})==1
        rows.extend([dict(pair=j,**r) for r in coords(a,b)])
    df=pd.DataFrame(rows);df.to_csv(O/'alignment.csv',index=False)
    print(df.groupby('pair')[['dx','dy','zero','best']].median(),shutil.disk_usage(O).free)
    js='const assets={},fields='+json.dumps(meta)+',original='+json.dumps(doc)+',registration='+df.groupby('pair')[['dx','dy','zero','best']].median().to_json(orient='index')+';'
    (A/'catalog.js').write_text(js,encoding='utf8')
    for t in meta:
        m=catalog[t['key']];x,y,z=t['x'],t['y'],t['z'];name=t['name']
        src=ML/'native'/(name+'.tif')
        assert sha(src)==t['sha']
        with v.czifile.CziFile(str(root/m.source)) as c:
            stack=np.stack([v.read(c,m,i)[y:y+1024,x:x+1024].copy() for i in (range(z-2,z+3) if m.Z>1 else [0])])
        native=stack[len(stack)//2]
        assert np.array_equal(native,tifffile.imread(src))
        label_assets(t,m,stack)
        dst=F/(name+'.npz')
        maps=features(stack if m.Z>1 else native,params[m.key],m.peak,m.dz)
        with np.load(root/'results/native_review'/(name+'_features.npz')) as prev:
            for k,xm in maps.items():
                assert xm.shape==native.shape and np.isfinite(xm).all()
                np.testing.assert_array_equal(xm[416:608,416:608],prev[k])
        if not dst.exists():
            if shutil.disk_usage(O).free<300*2**20:raise RuntimeError('Low disk space')
            temp=dst.with_suffix('.tmp')
            with temp.open('wb') as out:np.savez_compressed(out,**maps)
            temp.replace(dst)
        with np.load(dst) as arch:
            for k,xm in maps.items():np.testing.assert_array_equal(xm,arch[k])
        index.append(dict(name=name,sha=t['sha'],features=len(maps),shape='1024x1024',first=z-len(stack)//2,last=z+len(stack)//2,bytes=dst.stat().st_size,archive_sha=sha(dst)))
        pd.DataFrame(index).to_csv(F/'index.csv',index=False)
        stamp(O,name+'_done',[src,dst,A/(name+'.js')])
        print(name,len(maps),dst.stat().st_size,flush=True)
    stamp(O,'assets_done',[draft,A/'catalog.js',O/'alignment.csv',F/'index.csv',Path(__file__)])
if __name__=='__main__':build()
