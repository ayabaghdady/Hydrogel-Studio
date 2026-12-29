"""Three independent Qt launches of the isolated numerical candidate."""
import os,sys,subprocess
os.environ['QT_QPA_PLATFORM']='offscreen'
from studio.sel_distance import *
def once(n):
    from studio.workstation import Studio,QApplication
    import studio.backend as api
    import mod_native
    from unittest.mock import patch
    app=QApplication([]);w=Studio();w.show()
    def wait():
        while w.job.isRunning():app.processEvents();time.sleep(.03)
        for _ in range(12):app.processEvents()
        assert not w.error,w.error
    k='C2bis_AF555';m=cat[k];w.key.setCurrentText(k);w.z.setValue(26)
    rows=[]
    def check(label):
        w.start();wait()
        a=w.data;assert a['meta']['method']=='Modular'
        rec=dict(process=n,field=label,count=len(a['table']))
        for key in ['raw','instances','measured','points','lengths']:rec[key]=hash_array(a[key])
        rec['geometry']=hashlib.sha256(a['table'].to_csv(index=False).encode()).hexdigest()
        rows.append(rec)
        if n==0:
            dst=S/('ui_'+label);dst.mkdir(exist_ok=True)
            api.export(a,dst)
            f=next(dst.rglob('layers.npz'));assert np.array_equal(np.load(f)['measured'],a['measured'])
            assert np.allclose(pd.read_csv(f.parent/'measurements.csv').area,a['table'].area)
    with patch.object(mod_native,'run0',stable):
        check('native')
        w.mode.setCurrentIndex(1);w.filtering.setCurrentText('none')
        a,_=get_case(3,2);b=noisy(a,m,5,4113105)
        with patch.object(api,'read',side_effect=lambda key,z:b[z-25]):
            check('synthetic_fixture')
    w.close()
    pd.DataFrame(rows).to_csv(S/f'launch{n}.csv',index=False)
if __name__=='__main__':
    if len(sys.argv)>1:once(int(sys.argv[1]))
    else:
        for i in range(3):subprocess.run([sys.executable,'-m','studio.sel_ui',str(i)],check=True)
        a=pd.concat([pd.read_csv(S/f'launch{i}.csv') for i in range(3)])
        print(a.groupby('field').nunique())
        assert a.drop(columns='process').groupby('field').nunique().eq(1).all().all()
