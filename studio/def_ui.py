"""Launch real Qt jobs and verify round trips against archived measured masks."""
import os
os.environ['QT_QPA_PLATFORM']='offscreen'
from studio.workstation import Studio,QApplication
from studio import backend as api
import time,hashlib
import numpy as np,pandas as pd
F=api.OUT/'definitive';S=api.OUT/'selective'
def main():
    app=QApplication([]);w=Studio();w.show();rows=[]
    assert w.method.currentText()=='Modular' and w.filtering.currentText()=='blind'
    w.mode.setCurrentIndex(1)
    for i,(k,z,method,noise,fil) in enumerate([
        ('C1_DsRed',0,'Modular',0,'blind'),
        ('C1_DsRed',0,'Otsu',0,'blind'),
        ('C1_DsRed',0,'Patch CNN',0,'blind'),
        ('C1_Bright',0,'Random Forest',0,'blind'),
        ('C2_AF555',112,'RF hybrid',0,'blind'),
        ('C2bis_AF555',82,'Patch CNN + watershed',0,'blind'),
        ('C3_AF555',359,'Canny',0,'blind'),
        ('C3_AF555',358,'Sobel',5,'none'),
        ('C3_AF555',358,'Watershed',5,'median')]):
        w.key.setCurrentText(k);w.z.setValue(z);w.method.setCurrentText(method);w.noise.setValue(noise);w.filtering.setCurrentText(fil)
        if i:assert not w.exportBtn.isEnabled()
        w.start()
        while w.job.isRunning():app.processEvents();time.sleep(.03)
        for _ in range(12):app.processEvents()
        assert not w.error,w.error
        a=w.data
        assert w.exportBtn.isEnabled() and [a['meta'][x] for x in ('key','z','method','noise','filtering')]==[k,z,method,noise,fil]
        digest=hashlib.sha256(a['measured'].tobytes()).hexdigest()
        if method in api.RESEARCH:
            assert np.isfinite(a['probability']).all()
            w.layer.setCurrentText('Probability');app.processEvents()
        if not noise:
            if method=='Modular':
                with np.load(S/f'accept/unseen_{k}_9/case.npz') as fixture:assert fixture['truth'].max()==11
                assert len(a['table'])==51
            else:
                p=S/f'comparison/native_{k}_-1/auto_0_0.npz'
                if p.exists():
                    with np.load(p) as ref:assert np.array_equal(a['measured'],ref[api.RESEARCH.get(method,method)]),method
        if i in (0,2,5,8):
            dst=F/'exports'/str(i);dst.mkdir(exist_ok=True,parents=True)
            api.export(a,dst);f=max(dst.rglob('layers.npz'),key=lambda f:f.stat().st_mtime)
            assert np.array_equal(np.load(f)['measured'],a['measured'])
            if len(a['table']):assert np.allclose(pd.read_csv(f.parent/'measurements.csv').area,a['table'].area)
            w.grab().save(str(F/f'window{i}.jpg'))
        rows.append(dict(key=k,z=z,method=method,noise=noise,filtering=fil,count=len(a['table']),hash=digest))
        pd.DataFrame(rows).to_csv(F/'ui.csv',index=False)
        print(k,z,method,len(a['table']),flush=True)
    w.close()
if __name__=='__main__':main()
