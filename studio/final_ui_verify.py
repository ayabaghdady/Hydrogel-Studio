"""Exercise the actual guided workstation and its export callback offscreen."""
import os
os.environ['QT_QPA_PLATFORM']='offscreen'
from studio.workstation import *
from studio.final_verify import V
from studio.production import unpack
from unittest.mock import patch
def run():
    app=QApplication([]);w=Studio()
    def wait():
        while w.job.isRunning():app.processEvents();time.sleep(.03)
        for _ in range(10):app.processEvents()
        assert not w.error,w.error
    try:
        w.key.setCurrentText('C1_DsRed');w.noise.setValue(0)
        w.start();wait()
        a=w.data;print(a['meta'],flush=True)
        assert a['meta']['method']=='Modular' and w.exportBtn.isEnabled()
        with np.load(D/'C1_DsRed/section0.npz') as f:
            l=unpack(f,'instances')*(unpack(f,'state')==1)
        assert np.array_equal(a['measured'],l)
        out=V/f'ui_{time.time_ns()}';out.mkdir()
        with patch.object(QFileDialog,'getExistingDirectory',return_value=str(out)):
            w.export();wait()
        path=next(out.rglob('run.json')).parent
        assert np.array_equal(np.load(path/'layers.npz')['measured'],l)
        assert json.loads((path/'run.json').read_text())['meta']['method']=='Modular'
        t=pd.read_csv(path/'measurements.csv')
        assert len(t)==51 and np.allclose(t.area,pd.read_csv(D/'C1_DsRed/objects0.csv').area)
        print(path,flush=True)
        w.noise.setValue(5);assert not w.exportBtn.isEnabled()
        w.key.setCurrentText('C2_AF555');w.full.setChecked(True)
        assert (D/'C2_AF555/preview.npz').exists()
        w.start();wait()
        assert w.data['meta']['full']
        dst=out/'volume';dst.mkdir();export_full(w.data,dst)
        assert len(pd.read_csv(dst/'components.csv'))==len(pd.read_csv(D/'C2_AF555/components.csv'))
        print('full export',len(w.data['table']))
    finally:w.close()
if __name__=='__main__':run()
