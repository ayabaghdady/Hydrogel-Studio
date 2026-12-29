"""Read all volume masks. Display block sampling only. Coordinates in micrometers."""
from phys_volume import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
def render():
    fig,ax=plt.subplots(3,3,figsize=(14,11),layout='constrained')
    checks=[]
    for i,t in enumerate(fields[2:]):
        key=t['key'];m=cat[key];folder=V/key
        while not (folder/'complete.json').exists():time.sleep(5)
        rec=json.loads((folder/'complete.json').read_text())
        rows=pd.read_csv(folder/'slices.csv')
        lut=np.load(folder/'global_ids.npy')
        tab=pd.read_csv(folder/'components.csv.gz')
        samples=[];cross=[];counts=np.zeros(len(tab)+1,'int64')
        for z,r in rows.iterrows():
            l=np.load(folder/f'z{z:04d}.npz')['local_labels']
            assert l.shape==(m.Y,m.X) and l.max()==r.components
            num=np.bincount(l.ravel())
            assert num[1:].sum()==r.network_voxels
            base=int(r.offset)+1
            np.add.at(counts,lut[base:base+len(num)-1],num[1:])
            if z==t['z']:plane=l>0
            cross.append(l[m.Y//2]>0)
            samples.append(l[::8,::8]==0)
        np.testing.assert_array_equal(tab.voxels.to_numpy(),counts[1:])
        assert len(rows)==m.Z and counts.sum()==rec['network_voxels']
        checks.append(rec)
        # Oblique parallel projection of the material hypothesis in a cutaway.
        block=np.array(samples);block[:,:,:32]=False
        z,y,x=np.nonzero(block[0:len(block)*2//3:2,::2,::2])
        X=x*(16*m.dx);Y=y*(16*m.dy);Z=z*(2*m.dz)
        # Rotate around Z then incline the camera 32 degrees.
        u=.8660254*X-.5*Y;v=.5*X+.8660254*Y
        h=.53*v+.848*Z;dep=.848*v-.53*Z
        pix=800/(m.X*m.dx*1.5)
        x0=np.rint((u+.51*m.X*m.dx)*pix).astype('i');y0=np.rint(h*pix).astype('i')
        depth=np.full((y0.max()+12,800),-np.inf,'f')
        np.maximum.at(depth,(y0,x0),dep)
        depth=nd.maximum_filter(depth,9);front=depth>-np.inf
        depth[~front]=0
        gy,gx=np.gradient(nd.gaussian_filter(depth*pix,1.3))
        light=(.65+(.6*gx-.4*gy+.35)/np.sqrt(1+gx*gx+gy*gy)*.45)
        rgb=np.clip(light[...,None]*np.array([.32,.82,.8]),0,1);rgb[~front]=[.045,.09,.13]
        ax[i,0].imshow(plane,cmap='gray_r',extent=[0,m.X*m.dx,m.Y*m.dy,0])
        ax[i,0].set_title(f'{key}   XY   z={t["z"]}')
        ax[i,1].imshow(cross,cmap='gray_r',extent=[0,m.X*m.dx,m.Z*m.dz,0],aspect='equal',interpolation='nearest')
        ax[i,1].set_title('XZ, mid-Y   |   axial step %.2f µm'%m.dz)
        for k in (0,1):
            ax[i,k].set_xlabel('X (µm)');ax[i,k].set_ylabel(('Y' if k==0 else 'Z')+' (µm)')
        ax[i,2].imshow(rgb);ax[i,2].axis('off');ax[i,2].set_title('3D material • sampled cutaway')
        print(key,'all cross sections verified',flush=True)
    fig.savefig(R/'volumes.png',dpi=135)
    pd.DataFrame(checks).to_csv(R/'volumes.csv',index=False)
if __name__=='__main__':render()
