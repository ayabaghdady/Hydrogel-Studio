"""Remove the shared final intensity gate from the V4 volume diagnostic."""
from auto_methods import *
def run():
    rows=[]
    for t in fields[2:]:
        m=cat[t['key']];p=params[m.key]
        with np.load(D/(m.key+'_volume.npz')) as prior:
            a=prior['native'];sp=tuple(prior['spacing'])
            f=nd.gaussian_filter(a.astype('f'),p['sigma']/np.array(sp))
            bg=nd.uniform_filter(f,size=(1,)+(2*round(12*p['sigma']/m.dx)+1,)*2)
            signal=np.arcsinh((f-bg)/(bg+3*p['noise']))
            g,keep=core.gradient(signal,sp);hi=core.threshold_otsu(g)
            strong=keep&(g>hi)
            raw=dict(Sobel=strong,Canny=core.follow(keep&(g>hi*options['weak_ratio']),strong,nd.generate_binary_structure(3,1)),Otsu=signal>core.threshold_otsu(signal),Watershed=signal>=0)
            out={}
            for k,wall in raw.items():
                l,n=nd.label(~wall)
                opened=np.isin(l,core.frame_ids(l,range(3)))&~wall
                closed=~(opened|wall)
                ids=nd.label(closed)[0]
                if k=='Watershed' and closed.any():ids,_=core.bodies(closed,core.distance(closed,sp),sp,p['sigma'],True)
                assert np.array_equal(ids>0,closed)
                out[k+'_open']=opened;out[k+'_ids']=ids;out[k+'_barrier']=wall
                rows.append(dict(name=t['name'],method=k,v4_wall_difference_from_otsu=(prior[k+'_network']!=prior['Otsu_network']).mean(),alternative_wall_difference_from_otsu=(wall!=raw['Otsu']).mean(),axial_sigma_vox=p['sigma']/m.dz,closed_voxels=closed.sum(),closed_ids=ids.max(),frame_connected=opened.mean()))
            np.savez_compressed(D/(m.key+'_independent3D.npz'),**out)
    pd.DataFrame(rows).to_csv(D/'volume_ablation.csv',index=False)
if __name__=='__main__':run()
