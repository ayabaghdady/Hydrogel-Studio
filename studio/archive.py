"""Lossless native release access without loading whole stacks."""
from studio.production import paths,cat,unpack,np,cv2
from studio.stack_view import global_ids
def section_layers(key,z):
    p=paths(key)
    with np.load(p/f'section{z}.npz') as q:
        state=unpack(q,'state');l=unpack(q,'instances');op=unpack(q,'open')
        contact=q['faces'][op]
        return dict(candidate=state!=0,instances=l,regions=unpack(q,'region'),
                    measured=l*(state==1),partial=op*(contact==1),channels=op*(contact>=2),
                    unresolved=l*(state==2),singleton_flag=(l>0)&(np.bincount(l.ravel())[l]==1),
                    points=q['points'],lengths=q['lengths'])
def volume_layers(key,z):
    if cat[key].Z<=1:raise ValueError('Planar acquisition')
    p=paths(key)
    g=dict(np.load(p/'graph.npz'))
    l=global_ids(p,z,g)
    ctx=cv2.imread(str(p/f'domain{z}.png'),-1)
    chord=cv2.imread(str(p/f'chord{z}.png'),-1)
    if ctx is None or chord is None:raise FileNotFoundError('Domain pass incomplete')
    assert np.array_equal(ctx>0,l>0)
    return dict(global_ids=l,network_state=g['state'][l],context=ctx,x_chord_um=np.where(chord,chord*cat[key].dx,np.nan))
if __name__=='__main__':
    import json,pandas as pd,hashlib
    from studio.backend import OUT
    from pathlib import Path
    D=OUT/'release';rows=[]
    for k,m in cat.items():
        p=paths(k)
        layers=section_layers(k,m.Z//2)
        assert np.array_equal(layers['instances'],layers['measured']+layers['unresolved'])
        if m.Z==1:continue
        d=json.loads((p/'checked.json').read_text())
        d.update(json.loads((p/'domain.json').read_text()))
        for j in ('chord','domain'):assert len(list(p.glob(j+'*.png')))==m.Z
        for z in [0,m.Z//2,m.Z-1]:volume_layers(k,z)
        rows.append(d)
    f=pd.DataFrame(rows);f.to_csv(D/'volumes.csv',index=False)
    print(f[['key','possible_exterior','bracketed_open','enclosed_fraction']])
    print(f.voxels.sum(),f.components.sum(),sum(a.stat().st_size for a in D.rglob('*') if a.is_file())/2**30)
    files=list(Path('studio').glob('*.py'))+[Path('src/mod_model.py'),Path('src/repair_model.py'),Path('src/phys_measure.py'),Path('results/studio/recovery/weights.npy')]
    (D/'manifest.json').write_text(json.dumps({str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},indent=2))
