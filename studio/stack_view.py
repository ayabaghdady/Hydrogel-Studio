"""Only sampled previews. Measurements always come from native-resolution component table."""
from studio.backend import *
D=OUT/'release'
def global_ids(p,z,graph,stride=1):
    l=np.load(p/f'local{z}.npy',mmap_mode='r')[::stride,::stride]
    ids=graph['g'][graph['off'][z]:graph['off'][z+1]+1].copy()
    ids[0]=0
    return ids[l]
def load_full(key,z,cancel,progress):
    p=D/key;m=catalog()[key]
    if not (p/'stack.json').exists():raise ValueError('Full-stack processing not complete for this channel')
    summary=json.loads((p/'stack.json').read_text())
    tab=pd.read_csv(p/'components.csv')
    stride=16 if m['Z']>250 else 12
    path=p/'preview.npz'
    if not path.exists():
        g=dict(np.load(p/'graph.npz'));labels=[];raw=[]
        for j in range(m['Z']):
            if cancel():raise InterruptedError
            labels.append(global_ids(p,j,g,stride))
            with np.load(p/f'in{j}.npz') as f:raw.append(f['raw'][::stride,::stride].copy())
            progress(int(90*j/m['Z']))
        idx=np.stack(labels);raw=np.stack(raw)
        import os
        tmp=path.with_suffix(f'.{time.time_ns()}.npz')
        np.savez(tmp,labels=idx,raw=raw,state=g['state'][idx]);os.replace(tmp,path)
    with np.load(path) as a:l=a['labels'];v=a['state'];raw=a['raw']
    measured=l*(v==1)
    meta=dict(key=key,z=z,z0=0,x0=0,y0=0,dx=m['dx']*stride,dy=m['dy']*stride,dz=m['dz'],volume=True,full=True,stride=stride,method='Stack',filtering='blind',noise=0,seed=None)
    progress(100)
    return dict(raw=raw,instances=l,measured=measured,region=l,networks=l*((v==3)|(v==4)),state=np.minimum(v,3),native_state=v,summary=summary,meta=meta,table=tab,probability=None,boundary=find_boundaries(l))
def export_full(d,folder):
    p=D/d['meta']['key']
    d['table'].to_csv(folder/'components.csv',index=False)
    (folder/'source.json').write_text(json.dumps(dict(preview=d['meta'],native_folder=str(p),native_statistics=d['summary']),indent=2))
    np.savez_compressed(folder/'sampled_display_only.npz',labels=d['instances'],raw=d['raw'],state=d['native_state'])
