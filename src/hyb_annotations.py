"""Prepare blind review. Never copy a predicted mask into the annotation path."""
from hyb_audit import *
from PIL import Image,ImageDraw
import base64,io
def export():
    items=[];media=[];contact=Image.new('RGB',(800,1000),'white')
    d=ML/'native';d.mkdir(exist_ok=True)
    for i,m in enumerate(v.catalog().itertuples()):
        for j in [0,1]:
            name=f'{m.key}_{j}'
            with np.load(H/(name+'.npz')) as file:a=file['native']
            rec=pd.read_csv(H/(name+'.csv')).iloc[0]
            x,y,z=map(int,[rec.x,rec.y,rec.z])
            assert np.array_equal(a,v.read_one(m,z)[y:y+1024,x:x+1024])
            path=d/(name+'.tif')
            if not path.exists():tifffile.imwrite(path,a,compression='deflate')
            assert np.array_equal(a,tifffile.imread(path))
            lo,hi=np.percentile(a,[.3,99.9])
            im=Image.fromarray(np.uint8(255*np.clip((a.astype(float)-lo)/max(1,hi-lo),0,1)))
            buf=io.BytesIO();im.save(buf,format='PNG')
            media.append(base64.b64encode(buf.getvalue()).decode())
            contact.paste(im.resize((196,196)),(400*j,200*i))
            ImageDraw.Draw(contact).text((400*j+200,200*i+80),name+' Z'+str(z),fill='black')
            items.append(dict(name=name,key=m.key,x=x,y=y,z=z,dx=m.dx,group=cfg['groups'][m.key],role='development_only',source=Path(m.source).as_posix(),sha=sha(path),lo=lo,hi=hi))
    pd.DataFrame(items).to_csv(ML/'manifest.csv',index=False)
    contact.save(ML/'contact.png')
    stamp(ML,'annotation_images',[ML/'manifest.csv',*d.glob('*.tif')])
    template=root/'src/hybrid_label.html'
    if template.exists():
        html=template.read_text(encoding='utf-8-sig').replace('__IMAGES__',json.dumps(media)).replace('__ITEMS__',json.dumps(items))
        (ML/'annotate.html').write_text(html,encoding='utf8')
        stamp(ML,'annotation_done',[ML/'annotate.html',template,Path(__file__)])
def decode(doc,item):
    """Class 0 and class 4 always excluded. Instance 0 means no verified ID."""
    assert doc['name']==item['name'] and doc['sha']==item['sha'] and doc['schema']==1
    assert doc['reviewer'].strip()
    a=np.zeros(1024**2,'uint8');b=np.zeros(a.size,'uint32')
    last=0
    for start,length,cls,idx in doc['runs']:
        if not all(type(q) is int for q in (start,length,cls,idx)) or not(last<=start<start+length<=a.size and 1<=cls<=4 and 0<=idx<=65535 and (cls==1 or idx==0)):raise ValueError('Invalid raster run')
        last=start+length;a[start:last]=cls;b[start:last]=idx
    if not a.any():raise ValueError('Empty review')
    return a.reshape(1024,1024),b.reshape(1024,1024)
def ingest(path):
    doc=json.loads(path.read_text(encoding='utf8'))
    item=next(q for q in pd.read_csv(ML/'manifest.csv').to_dict('records') if q['name']==doc['name'])
    a,b=decode(doc,item)
    assert sha(ML/'native'/(item['name']+'.tif'))==item['sha']
    out=ML/'pending_review';out.mkdir(exist_ok=True)
    dest=out/(item['name']+'_'+sha(path)[:16]+'.npz')
    if not dest.exists():np.savez_compressed(dest,classes=a,instances=b,eligible_after_review=np.isin(a,[1,2,3]),document=json.dumps(doc))
    print(dest,'Pending expert adjudication')
if __name__=='__main__':
    if len(sys.argv)>1:
        for path in sys.argv[1:]:ingest(Path(path))
    else:export()
