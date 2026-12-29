"""Read-only input validation. All outputs are review derivatives."""
from hyb_annotations import decode
from hyb_audit import *
from PIL import Image,ImageDraw
import base64,io,re
path=root/'data/annotations/C1_DsRed_0_draft (1).json'
digest=sha(path)
D=ML/'draft_review'/digest[:12]
D.mkdir(parents=True,exist_ok=True)
doc=json.loads(path.read_text(encoding='utf-8-sig'))
meta=pd.read_csv(ML/'manifest.csv',float_precision='round_trip')
item=meta[meta.name==doc['name']].iloc[0].to_dict()
for k,val in item.items():assert doc[k]==val,(k,val,doc[k])
assert doc['status']=='draft' and doc['schema']==1
a,b=decode(doc,item)
m=next(t for t in v.catalog().itertuples() if t.key==doc['key'])
assert m.C==1 and m.channel=='DsRed' and m.bits==12 and m.Z==1
assert Path(m.source).as_posix()==doc['source'] and m.dx==m.dy==doc['dx']
x,y=doc['x'],doc['y']
assert 0<=x<=m.X-1024 and 0<=y<=m.Y-1024 and doc['z']==0
source=v.read_one(m,0)[y:y+1024,x:x+1024]
tiff=ML/'native'/(doc['name']+'.tif')
assert sha(tiff)==doc['sha'] and np.array_equal(source,tifffile.imread(tiff))
# Independently verify row-major decoding, foreground runs and image in editor.
runs=doc['runs'];ii=np.where(a.ravel()>0)[0]
assert len(ii)==sum(t[1] for t in runs)
assert np.array_equal(ii,np.concatenate([np.arange(t[0],t[0]+t[1]) for t in runs]))
assert np.array_equal(a.ravel()[ii],np.repeat([t[2] for t in runs],[t[1] for t in runs]))
assert np.array_equal(b.ravel()[ii],np.repeat([t[3] for t in runs],[t[1] for t in runs]))
html=(ML/'annotate.html').read_text(encoding='utf8')
imgs=json.loads(re.search(r',images=(\[.*?\]), \$=',html).group(1))
gray=np.uint8(np.clip((source.astype(float)-item['lo'])/(item['hi']-item['lo']),0,1)*255)
assert np.array_equal(gray,np.asarray(Image.open(io.BytesIO(base64.b64decode(imgs[meta.name.tolist().index(item['name'])])))))
colors=np.array([[0,0,0],[60,214,254],[255,166,63],[181,144,255],[249,106,144]])
names=['unreviewed','interior','material','exterior','uncertain']
counts=[]
for k in range(5):
    u=source[a==k];q=np.percentile(u,[10,50,90]) if u.size else [np.nan]*3
    counts.append(dict(code=k,label=names[k],pixels=len(u),percent=100*len(u)/a.size,p10=q[0],median_DN=q[1],p90=q[2]))
df=pd.DataFrame(counts);df.to_csv(D/'classes.csv',index=False)
labels,n=nd.label(a==1)
rows=[]
for j,sl in enumerate(nd.find_objects(labels),1):
    r,c=sl;u=labels[sl]==j
    rows.append(dict(component=j,pixels=int(u.sum()),left=c.start,top=r.start,right=c.stop-1,bottom=r.stop-1,frame=0 in [c.start,r.start] or 1024 in [c.stop,r.stop],ids=str(np.unique(b[sl][u]).tolist())))
pd.DataFrame(rows).to_csv(D/'components.csv',index=False)
for k,z in [('classes',a),('instances',b.astype('uint16'))]:
    tifffile.imwrite(D/(k+'.tif'),z,compression='deflate')
    assert np.array_equal(z,tifffile.imread(D/(k+'.tif')))
native=np.repeat(gray[...,None],3,axis=-1)
rgb=native.copy();mask=a>0
rgb[mask]=np.rint(.48*native[mask]+.52*colors[a[mask]]).astype('uint8')
Image.fromarray(rgb).save(D/'overlay.png')
Image.fromarray(native).save(D/'original.png')
Image.fromarray(colors[a].astype('uint8')).save(D/'labels.png')
panel=Image.new('RGB',(1024,512))
for i,img in enumerate([native,rgb]):panel.paste(Image.fromarray(img).resize((512,512)),(i*512,0))
panel.save(D/'comparison.png')
stats=dict(filename=path.name,sha256=digest,source_tiff_sha256=sha(tiff),CZI_XML_sha256=m.xml_sha256,run_count=len(runs),reviewer=doc['reviewer'],status=doc['status'],positive_IDs=np.unique(b[b>0]).tolist(),interior_ID0=int(((a==1)&(b==0)).sum()),marked=int(mask.sum()),coverage=100*mask.mean(),connected4=n,connected8=nd.label(a==1,np.ones((3,3)))[1],border_components=sum(r['frame'] for r in rows),editor_pixels_identical=True,czi_pixels_identical=True)
(D/'checks.json').write_text(json.dumps(stats,indent=2))
assert sha(path)==digest
print(D);print(df);print(stats);print(pd.DataFrame(rows).nlargest(15,'pixels').to_string(index=False))
