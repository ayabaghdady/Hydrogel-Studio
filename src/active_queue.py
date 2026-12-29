"""Candidate masks, targeted review queue and display-only images."""
from active_native import *
def enc(a):return base64.b64encode(a.tobytes()).decode()
def proposals(mask):
    l,n=nd.label(mask);edges=np.unique(np.r_[l[0],l[-1],l[:,0],l[:,-1]])
    border=np.isin(l,edges)&mask
    b=mask&~nd.binary_erosion(mask)
    return dict(runs=runs(l),count=n,bits=enc(np.packbits(b.ravel(),bitorder='little'))),border,l
def build():
    seedDocs={d['name']:d for d in [json.loads((root/'data/annotations'/f).read_text()) for f in files]}
    (O/'seeds.js').write_text('const seeds='+json.dumps(seedDocs)+';const active={};')
    rows=[];queue=[];sensitivity=[]
    overview=Image.new('RGB',(5*230,5*256),'#162330');pen=ImageDraw.Draw(overview)
    for r,t in enumerate(fields):
        name=t['name'];m=cat[t['key']];p=params[m.key]
        with np.load(O/(name+'.npz')) as file:q=file['context'];raw=file['raw']
        a=tifffile.imread(ML/'native'/(name+'.tif'))
        c=sparse(root/'data/annotations'/files[r])[0] if r<2 else np.zeros(a.shape,'B')
        unknown=c==0
        with np.load(H/(name+'.npz')) as file:
            intensity=file['Otsu_barrier'];edges=file['Canny_barrier']|file['Sobel_barrier']
            if r==0:intensity=~intensity
            basins=file['Watershed_enclosed']
        # A separate conservative hypothesis, no dilation or gap closing.
        rf=q>.5
        gate=rf&~intensity
        # Mean evidence at half the locked width, retain material veto.
        pooled=nd.gaussian_filter(q,p['width_um']/(2*m.dx))
        hybrid=(pooled>.5)&~intensity
        Image.fromarray(np.uint8(255*np.abs(2*q-1))).save(O/(name+'_confidence.png'))
        methods={};unc=1-2*np.abs(q-.5)
        for k,mask in [('Forest',rf),('Hybrid',hybrid),('Gate',gate)]:
            methods[k],border,l=proposals(mask)
            sizes=np.bincount(l[~border]);sizes[0]=0
            rows.append([name,k,m.dx,m.dz,p['sigma'],mask.mean(),border.mean(),np.count_nonzero(sizes),sizes.max(),(mask&unknown).sum(),(unc>=.8).mean(),(rf!=(raw>.5)).mean()])
        for threshold in [.4,.5,.6]:
            mask=q>threshold
            l,n=nd.label(mask);sizes=np.bincount(l.ravel())
            sizes[np.unique(np.r_[0,l[0],l[-1],l[:,0],l[:,-1]])]=0
            sensitivity.append([name,threshold,mask.mean(),np.count_nonzero(sizes),sizes.max()])
        items=[]
        for y in range(0,1024,128):
            for x in range(0,1024,128):
                sl=np.s_[y:y+128,x:x+128];u=unknown[sl]
                if not u.any():continue
                signals={'uncertainty':unc,'polarity conflict':rf==intensity,'axial change':np.abs(q-raw),'edge crossing':edges&rf,'basin disagreement':basins!=rf}
                vals={k:float(v[sl][u].mean()) for k,v in signals.items()}
                items.append(dict(x=x+64,y=y+64,unknown=float(u.mean()),**vals))
        # One spatially distinct query per reason. Avoid counting repeated views as validation.
        picks=[]
        for reason in ['uncertainty','polarity conflict','axial change' if r>=2 else 'edge crossing','basin disagreement']:
            choices=[z for z in items if all(np.hypot(z['x']-h['x'],z['y']-h['y'])>=256 for h in picks)]
            if not choices:continue
            best=max(choices,key=lambda z:z[reason]*z['unknown'])
            picks.append(dict(**best,reason=reason))
        if r>=2:
            # One wall-straddling review window to counter homogeneous dark queries.
            weights=nd.uniform_filter((edges.astype('f')*(1+unc)),size=128)
            yy,xx=np.ogrid[:1024,:1024]
            weights[(yy<64)|(xx<64)|(yy>960)|(xx>960)]=-1
            for z in picks[:3]:weights[(yy-z['y'])**2+(xx-z['x'])**2<192**2]=-1
            y,x=np.unravel_index(weights.argmax(),weights.shape)
            picks[3]=dict(x=int(x),y=int(y),reason='edge density',unknown=1.,density=float(weights[y,x]))
        queue.extend([dict(name=name,z=t['z'],priority=i+1,**z) for i,z in enumerate(picks)])
        payload=dict(methods=methods,queries=picks,score=enc(np.uint8(255*q+.5)))
        (O/(name+'.js')).write_text('active['+json.dumps(name)+']='+json.dumps(payload,separators=(',',':'))+';')
        gray=np.uint8(np.clip((a.astype(float)-t['lo'])/(t['hi']-t['lo']),0,1)*255)
        orig=np.repeat(gray[...,None],3,axis=-1)
        def overlay(mask):
            im=orig.copy();im[mask]=.5*im[mask]+np.array([10,104,121]);return im
        shown=Image.fromarray(orig);d=ImageDraw.Draw(shown)
        for i,z in enumerate(picks):
            x,y=z['x'],z['y'];d.rectangle((x-64,y-64,x+63,y+63),outline='gold',width=4)
            d.text((x-57,y-57),str(i+1),fill='gold',stroke_width=2,stroke_fill='black',font_size=44)
        panels=[shown,Image.fromarray(overlay(rf)),Image.fromarray(np.uint8(255*q)),Image.fromarray(np.uint8(255*unc)),Image.fromarray(overlay(hybrid))]
        for j,(im,title) in enumerate(zip(panels,['queries','forest','interior_score','uncertainty','hybrid'])):
            im.save(O/(name+'_'+title+'.png'))
            pen.text((j*230+3,r*256+3),name if not j else title,fill='white',font_size=15)
            overview.paste(im.convert('RGB').resize((228,228)),(j*230,r*256+25))
        print(name,len(methods['Forest']['runs']),flush=True)
    overview.save(O/'comparison.png')
    pd.DataFrame(queue).to_csv(O/'queue.csv',index=False)
    pd.DataFrame(rows,columns='name method dx dz sigma fraction frame_fraction enclosed largest_px predicted_unknown_pixels ambiguous_fraction changed_by_z'.split()).to_csv(O/'summary.csv',index=False)
    pd.DataFrame(sensitivity,columns='name threshold fraction enclosed largest_px'.split()).to_csv(O/'sensitivity.csv',index=False)
if __name__=='__main__':build()
