"""Read-only input checks and full-plane scheduling. No fitting or inference."""
from editor_assets import coords
from hyb_annotations import decode
from hyb_audit import *
from PIL import Image,ImageDraw
out=ML/'paired_review'
out.mkdir(exist_ok=True)
cat={m.key:m for m in v.catalog().itertuples()}
meta=pd.read_csv(ML/'manifest.csv',float_precision='round_trip').to_dict('records')
def schedule():
    # No annotation lookup here. Downstream predictors must return a whole plane.
    for m in cat.values():
        for z in range(m.Z):
            yield dict(key=m.key,source=m.source,C=m.C,z=z,height=m.Y,width=m.X,group=cfg['groups'][m.key])
def infer_all(predict,write):
    for job in schedule():
        m=cat[job['key']]
        result=predict(m,job['z'])
        assert result.shape[-2:]==(m.Y,m.X)
        write(job,result)
def parts(mask):
    l,n=nd.label(mask)
    for i,sl in enumerate(nd.find_objects(l),1):
        y,x=sl
        yield [i,int((l[sl]==i).sum()),x.start,y.start,x.stop-1,y.stop-1,int(min(x.start,y.start)==0 or max(x.stop,y.stop)==1024)]
def run():
    jobs=pd.DataFrame(schedule())
    assert not jobs.duplicated(['source','C','z']).any() and len(jobs)==sum(m.Z for m in cat.values())
    jobs.to_csv(out/'planned_planes.csv',index=False)
    print(jobs.groupby('key').size())
    masks=[];raw=[];rows=[];comp=[];prop=[]
    sheet=Image.new('RGB',(1024,1024))
    for t in meta:
        name=t['name']
        if not name.endswith('_0'):continue
        m=cat[t['key']];x,y,z=t['x'],t['y'],t['z']
        path=ML/'native'/(name+'.tif')
        assert t['source']==Path(m.source).as_posix() and t['dx']==m.dx==m.dy and sha(path)==t['sha']
        a=v.read_one(m,z)[y:y+1024,x:x+1024]
        assert a.shape==(1024,1024) and np.array_equal(a,tifffile.imread(path))
        gray=np.uint8(np.clip((a.astype(float)-t['lo'])/(t['hi']-t['lo']),0,1)*255)
        im=Image.fromarray(gray).convert('RGB')
        with np.load(H/(name+'.npz')) as file:
            assert np.array_equal(a,file['native'])
            for method in core.methods:
                L=file[method+'_labels'];sizes=np.bincount(L.ravel());sizes[0]=0
                k=sizes.argmax();yy,xx=np.where(L==k) if k else ([],[])
                prop.append([name,z,method,np.count_nonzero(sizes),sizes[k],int(np.median(xx)) if k else '',int(np.median(yy)) if k else '',np.mean(a==0),np.percentile(a,99)])
        if not name.startswith('C1'):
            im.save(out/(name+'.png'));continue
        f,=(root/'data/annotations').glob(name+'_review_*.json')
        d=json.loads(f.read_text(encoding='utf-8-sig'))
        assert all(d[k]==val for k,val in t.items()) and d['status']=='draft'
        c,b=decode(d,t);e=d['reviewV2'];p=np.zeros(c.size,bool)
        for start,n in e['partial']:
            assert type(start)==type(n)==int and 0<=start<start+n<=p.size and not p[start:start+n].any()
            p[start:start+n]=True
        p=p.reshape(c.shape);assert np.all((c[p]==1)&(b[p]==0))
        assert not e['owner'] and not e['serial']
        c[p]=5
        counts=np.bincount(c.ravel(),minlength=6)
        ids=np.unique(b[b>0]);u=(c==1)&(b==0)
        print(name,counts,ids,u.sum(),len(e['decisions']))
        rows.append([f.name,sha(f),*counts,int(u.sum()),len(ids),len(e['decisions'])])
        r=len(raw);raw.append(a);masks.append((c,b))
        sheet.paste(im.resize((512,512)),(0,512*r))
        arr=np.array(im)
        for j,col in enumerate([(0,210,255),(255,153,30),(154,85,255),(255,40,90),(78,255,90)],1):
            arr[c==j]=arr[c==j]*.42+.58*np.array(col)
        im=Image.fromarray(arr);draw=ImageDraw.Draw(im)
        for label,mask in [('partial',p),('pending',u)]+[(str(k),b==k) for k in ids]:
            for part in parts(mask):
                comp.append([name,label,*part]);_,_,x0,y0,x1,y1,_=part
                draw.text((x0,y0),label,fill='white',stroke_width=2,stroke_fill='black',font_size=19)
        im.save(out/(name+'.png'));sheet.paste(im.resize((512,512)),(512,512*r))
    sheet.save(out/'pair.png')
    def table(name,rows,cols):
        pd.DataFrame(rows,columns=cols.split()).to_csv(out/(name+'.csv'),index=False)
    table('audit',rows,'file hash unknown interior_without_partial wall exterior uncertain partial pending_ID0 ids decisions')
    table('components',comp,'field ID patch pixels x0 y0 x1 y1 frame')
    table('candidates',prop,'field z method count largest_px median_x median_y zero_fraction p99')
    align=pd.DataFrame(coords(*raw));align.to_csv(out/'offsets.csv',index=False)
    (a,i),(b,j)=masks
    for shift in (0,1):
        A=a[:,:1024-shift];B=b[:,shift:]
        cross=np.bincount((A*6+B).ravel(),minlength=36).reshape(6,6)
        np.savetxt(out/f'cross_{shift}.csv',cross,delimiter=',',fmt='%d')
        print(shift,cross)
        pairs=np.unique(np.stack((i[:,:1024-shift],j[:,shift:]),-1).reshape(-1,2),axis=0,return_counts=True)
        table(f'ids_{shift}',[[x,y,n] for (x,y),n in zip(*pairs) if x*y],'Bright DsRed overlap_px')
if __name__=='__main__':run()
