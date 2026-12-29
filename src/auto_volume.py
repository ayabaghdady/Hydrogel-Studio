"""Calibrated native 3D sanity checks centered on the acquired AF555 crops."""
from auto_methods import *
def run():
    rows=[];panel=Image.new('RGB',(5*212,3*320),'#1c2633');d=ImageDraw.Draw(panel)
    for i,t in enumerate(fields[2:]):
        m=cat[t['key']];p=params[m.key]
        z=t['z'];x=t['x']+416;y=t['y']+416
        a=np.stack([v.read_one(m,h)[y:y+192,x:x+192].copy() for h in range(z-4,z+5)])
        shape=a.shape;sp=(m.dz,m.dx,m.dx)
        gray=np.uint8(np.clip((a.astype(float)-t['lo'])/(t['hi']-t['lo']),0,1)*255)
        out=dict(native=a,spacing=sp)
        for j,k in enumerate(['native']+core.methods):
            rgb=np.repeat(gray[...,None],3,axis=-1)
            if j:
                b=core.detect(a,sp,p['sigma'],k,gap=0,radius=0)
                assert not b['added'].any() and not (b['partial']&b['region']).any()
                for key in ('network','labels','region','partial','uncertain'):out[k+'_'+key]=b[key]
                rgb[b['wall']]=[245,161,65];rgb[b['partial']]=[177,117,239];rgb[b['region']]=[72,214,222]
                rows.append(dict(name=t['name'],z=z,method=k,dz=m.dz,dx=m.dx,wall=b['wall'].mean(),network=b['network'].mean(),closed_voxels=b['region'].sum(),closed_um3=b['region'].sum()*np.prod(sp),axial_partial_voxels=b['partial'].sum(),closed_components=nd.label(b['region'])[1]))
            X=j*212;Y=i*320
            d.text((X+6,Y+4),k if j else m.key,fill='white',font_size=15)
            panel.paste(Image.fromarray(rgb[4]),(X+6,Y+28))
            # XZ strip with true voxel aspect. No interpolation used in analysis.
            panel.paste(Image.fromarray(rgb[:,96]).resize((192,round(9*m.dz/m.dx)),Image.Resampling.NEAREST),(X+6,Y+224))
        np.savez_compressed(D/(m.key+'_volume.npz'),**out)
    panel.save(D/'volume.png')
    pd.DataFrame(rows).to_csv(D/'volume.csv',index=False)
if __name__=='__main__':run()
