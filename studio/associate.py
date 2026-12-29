"""Track measured cross sections without relabeling the 3D graph."""
from studio.archive import *
from studio.backend import OUT
from studio.stack_view import global_ids
import time,pandas as pd
Q=OUT/'submission';Q.mkdir(exist_ok=True)
def study(k):
    m=cat[k];p=paths(k);dst=Q/k;dst.mkdir(exist_ok=True)
    table=pd.read_csv(OUT/'release/sections.csv');table=table[table.key==k]
    idx=dict(np.load(p/'graph.npz'))
    rows=[];edges=[];counter=0;prev=None;mapping={};views=[]
    for z in range(m.Z):
        with np.load(p/f'section{z}.npz') as f:
            a=unpack(f,'instances').astype('i')*(unpack(f,'state')==1)
        now={r.id:r for r in table[table.z==z].itertuples()}
        ids=np.zeros(a.max()+1,'i')
        if z:
            hit=(a>0)&(prev>0)
            codes,num=np.unique(prev[hit].astype('i8')*len(ids)+a[hit],return_counts=True)
            pairs=[]
            for code,n in zip(codes,num):
                i,j=divmod(int(code),len(ids));x,y=old[i],now[j]
                frac=n/min(x.px,y.px)
                if frac<.1:continue
                dist=np.hypot(x.x_um-y.x_um,x.y_um-y.y_um)
                ratio=min(x.area,y.area)/max(x.area,y.area)
                shape=min(x.aspect,y.aspect)/max(x.aspect,y.aspect)
                iou=n/(x.px+y.px-n)
                pairs.append(dict(z=z,src=i,dst=j,overlap=frac,iou=iou,distance_um=np.hypot(dist,m.dz),shift_um=dist,area_ratio=ratio,aspect_ratio=shape,src_track=mapping[i]))
            src=np.bincount([r['src'] for r in pairs]);end=np.bincount([r['dst'] for r in pairs])
            for r in pairs:
                i,j=r['src'],r['dst']
                radius=np.sqrt(min(old[i].area,now[j].area)/np.pi)
                split=src[i]>1;merge=end[j]>1
                linked=not(split or merge) and r['overlap']>=.5 and r['area_ratio']>=.5 and r['aspect_ratio']>=.5 and r['shift_um']<=radius+m.dz
                if linked:ids[j]=mapping[i]
                r.update(split=split,merge=merge,linked=linked)
        gl=global_ids(p,z,idx)
        for i,r in now.items():
            if not ids[i]:counter+=1;ids[i]=counter
        if z:
            for r in pairs:r['dst_track']=ids[r['dst']]
            edges+=pairs
        # Count native co-location with the independent 3D segmentation.
        use=a>0
        code,n=np.unique(a[use].astype('i8')*len(idx['state'])+gl[use],return_counts=True)
        best={}
        for c,h in zip(code,n):
            i,j=divmod(int(c),len(idx['state']))
            if h>best.get(i,(0,0))[0]:best[i]=(h,j)
        for i,r in now.items():
            h,j=best[i]
            rows.append(dict(track=ids[i],z=z,id=i,x=r.x_um,y=r.y_um,area=r.area,global_id=j,state=idx['state'][j],fraction=h/r.px))
        np.save(dst/f'ids{z}.npy',ids)
        views.append(ids[a[::8,::8]])
        prev=a;old=now;mapping=ids
    f=pd.DataFrame(rows);g=pd.DataFrame(edges)
    f.to_csv(dst/'nodes.csv',index=False);g.to_csv(dst/'edges.csv',index=False)
    t=f.groupby('track').agg(first=('z','min'),last=('z','max'),samples=('id','size'),mean_area=('area','mean'),total=('area','sum'))
    t['span_um']=(t['last']-t['first'])*m.dz;t['section_integral_um3']=t.total*m.dz
    t.to_csv(dst/'tracks.csv');np.save(dst/'preview.npy',np.stack(views))
    assert len(f)==len(table) and (t['last']-t['first']+1==t.samples).all()
    print(k,len(t),(t.samples>1).sum(),t.samples.max(),g.linked.sum(),g.split.sum(),g['merge'].sum(),flush=True)
if __name__=='__main__':
    for k in list(cat)[2:]:study(k)
