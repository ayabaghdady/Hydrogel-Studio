from repair_fields import *
def verify():
    lock()
    r=pd.read_csv(B0/'fields.csv');d=pd.read_csv(B0/'tests.csv')
    assert len(d)==88 and len(r)==110
    flags=[]
    for k,z in native_jobs:
        p=folder(k,z);m=cat[k]
        row=r[(r.key==k)&(r.z==z)&(r['mode']=='auto')&(r.context=='full')].iloc[0]
        for tag in ['full','crop']:
            obj=p/(tag+'_objects.csv')
            with np.load(p/(tag+'.npz')) as file:
                l=file['labels'];state=file['state'];n=file['lengths'].astype(int);pts=file['points']
                assert np.array_equal(l>0,state==1)
                assert n.sum()==len(pts)
                assert np.array_equal(pts[np.cumsum(n)-n],pts[np.cumsum(n)-1])
                assert np.isfinite(pts).all()
                assert np.array_equal(np.unique(l)[1:],np.unique(pts[:,0]))
                if l.any():
                    t=pd.read_csv(obj)
                    assert t.px.min()>1 and (t.b>0).all() and (t.a>=t.b).all()
                    assert np.isfinite(t[['a','b','x_px','y_px','perimeter','area','ellipse','eccentricity','radial_rms']]).all().all()
                    assert np.isclose(t.area.sum(),(l>0).sum()*m.dx*m.dy)
                    assert np.array_equal(t.px,np.bincount(l.ravel())[t.id])
        tests=d[(d.key==k)&(d.z==z)]
        assess=tests[(tests.kind=='noise1')|((tests.context=='crop')&(tests.ref_n>0))]
        ok=(assess.iou>=G['iou'])&(assess.dn<=G['count'])&(assess.da<=G['area'])&(assess.ref_n>0)
        passed=dict(calibrated=np.isclose(row.dx,m.dx)&np.isclose(m.dx,m.dy),no_single=row.single==0,geometry=True,nonempty=row.objects>0,occupancy=row.occupancy<=G['max_occupancy'],fragmentation=row.objects<=row.resolved_parents*(1+G['count']),retention=row.supported_pixels>0 and row.selected_pixels>=row.supported_pixels*(1-G['area']),stability=ok.all())
        if z==217:
            v=np.load(p/'trace.npz')['cc'];sel=v==np.bincount(v.ravel())[1:].argmax()+1
            L=np.load(p/'full.npz')['labels']
            passed['retention']&=(L[sel]>0).mean()>=1-G['area']
        flags.append(dict(key=k,z=z,**passed,assessed=len(ok),failed_checks=(~ok).sum(),failed_conditions=' '.join(assess.kind[~ok]),passed=all(passed.values())))
    f=pd.DataFrame(flags);f.to_csv(B0/'gates.csv',index=False)
    print(f[['key','z','failed_conditions','passed']].to_string(index=False))
    print(f.sum(numeric_only=True))
    print(r.query("context=='full' and mode=='auto'")[['key','z','objects','occupancy','uncertain','edge','resolved_parents']].round(4).to_string(index=False))
    (B0/'decision.json').write_text(json.dumps(dict(gate='PASS' if f.passed.all() else 'STOP',passed=int(f.passed.sum()),fields=len(f),full_run=False),indent=2))
if __name__=='__main__':verify()
