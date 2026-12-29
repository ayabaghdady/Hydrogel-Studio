"""Verify every CZI plane without running bulk segmentation."""
from studio.backend import *
import phase1_v3 as v
from PIL import Image
p=OUT/'audit';p.mkdir(exist_ok=True)
df=v.catalog()
a=pd.read_csv(ROOT/'results/phase1_v3/exploration/planes.csv').set_index(['key','z'])
rows=[]
for m in df.itertuples():
    assert m.xml_sha256==catalog()[m.key]['xml_sha256']
    with v.czifile.CziFile(str(ROOT/m.source)) as c:
        for j in range(m.Z):
            x=v.read(c,m,j)
            lo,hi=int(x.min()),int(x.max())
            assert (lo,hi)==tuple(a.loc[(m.key,j),['minimum','maximum']])
            rows.append(dict(key=m.key,z=j,min=lo,max=hi))
    print(m.key,m.X,m.Y,m.Z,m.dx,m.dz,flush=True)
d=pd.DataFrame(rows);assert len(d)==725
d.to_csv(p/'planes.csv',index=False)
df.merge(d.groupby('key').agg({'min':'min','max':'max'}),on='key').to_csv(p/'catalog.csv',index=False)
# Single review packet, chosen by fractional depth, before consulting predictions.
rng=np.random.default_rng(882121)
review=[]
for i,(k,z) in enumerate(rng.permutation([('C1_Bright',0),('C1_DsRed',0),('C2_AF555',73),('C2bis_AF555',53),('C3_AF555',143),('C3_AF555',330)])):
    z=int(z);x=read(k,z);y0,x0=np.array(x.shape)//2-256
    tile=x[y0:y0+512,x0:x0+512]
    name='R'+str(i+1)
    target=p/'review';target.mkdir(exist_ok=True)
    lo,hi=np.percentile(tile,[.25,99.75])
    Image.fromarray(np.uint8(255*np.clip((tile-lo)/max(1,hi-lo),0,1))).save(target/(name+'.png'))
    Image.fromarray(tile).save(target/(name+'.tif'))
    review.append(dict(id=name,key=k,z=z,y=y0,x=x0,dx=catalog()[k]['dx']))
pd.DataFrame(review).to_csv(p/'review_key.csv',index=False)
print('Verified',len(d))
