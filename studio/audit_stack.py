from studio.stack_release import *
from studio.stack_view import load_full
from matplotlib.figure import Figure
def verify_one(k):
    p=paths(k);m=cat[k]
    done=p/'checked.json'
    if done.exists():return
    while not (p/'stack.json').exists():
        if (D/'STOP').exists():return
        time.sleep(6)
    rec=json.loads((p/'stack.json').read_text())
    start=time.monotonic()
    finalize(k,rec['threshold'],verify=False)
    d=load_full(k,m.Z//2,lambda:False,lambda n:None)
    t=d['table'];assert len(t)==rec['components']
    assert np.isclose(t.voxels.sum(),rec['voxels']*rec['candidate_fraction'])
    assert (t.surface_um2>0).all() and np.isfinite(t.anisotropy).all()
    fig=Figure(figsize=(14,7),layout='constrained');ax=fig.subplots(2,3)
    v=d['raw'];n=d['native_state'];r=d['meta']['stride']
    from matplotlib.colors import ListedColormap
    cm=ListedColormap(['#101c2c','#27cfb1','#efb057','#496db2','#ea789b'])
    for j in range(3):
        axis=[0,1,2][j];i=v.shape[axis]//2;ratio=1 if not j else m.dz/(r*m.dx)
        a=v.take(i,axis);ax[0,j].imshow(a,cmap='gray',vmax=np.percentile(a,99.5),aspect=ratio)
        ax[1,j].imshow(n.take(i,axis),cmap=cm,vmin=0,vmax=4,aspect=ratio,interpolation='nearest')
        for u in ax[:,j]:u.axis('off')
        ax[0,j].set_title(['XY','XZ','YZ'][j])
    fig.suptitle(k+'   |   Whole acquisition   |   Blue face-connected, teal enclosed, amber unresolved, pink internal networks')
    fig.savefig(D/f'{k}.png',dpi=150)
    rec['audit_seconds']=time.monotonic()-start
    done.write_text(json.dumps(rec));print(k,rec,flush=True)
if __name__=='__main__':
    for k in list(cat)[2:]:verify_one(k)
