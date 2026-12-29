import os
os.environ['QT_QPA_PLATFORM']='offscreen'
from studio.workstation import *
from studio.qa_runs import A,cat,unpack,Z
from unittest.mock import patch
from PySide6.QtGui import QOffscreenSurface,QOpenGLContext
import traceback
def desktop():
    app=QApplication([]);w=Studio();w.resize(1440,920);w.show();rows=[]
    def wait():
        while w.job.isRunning():app.processEvents();time.sleep(.03)
        for _ in range(10):app.processEvents()
        if w.error:raise RuntimeError(w.error)
    def test(name,fn):
        try:fn();r='PASS';details=''
        except Exception:r='FAIL';details=traceback.format_exc()
        print(name,r,details[-220:],flush=True)
        rows.append(dict(test=name,status=r,details=details))
        pd.DataFrame(rows).to_csv(A/'desktop.csv',index=False)
    def plane(k,z,method='Modular',filtering='blind',noise=0,save=False):
        w.key.setCurrentText(k);w.z.setValue(z);w.method.setCurrentText(method);w.filtering.setCurrentText(filtering);w.noise.setValue(noise)
        assert not w.exportBtn.isEnabled() or w.data is None
        w.start();wait()
        a=w.data;meta=a['meta'];m=cat[k]
        assert meta['method']==method and meta['key']==k and meta['z']==z and meta['filtering']==filtering
        assert np.allclose([meta['dx'],meta['dy'],meta['dz']],[m.dx,m.dy,m.dz],equal_nan=True)
        raw=np.load(D/k/f'in{z}.npz')['raw']
        assert np.array_equal(a['raw'],raw) and raw.shape==(m.Y,m.X) and raw.max()<=m.peak
        l=a['measured'];tab=a['table']
        assert np.array_equal(l>0,a['state']==1) and len(tab)==len(np.unique(l[l>0]))
        if len(tab):
            assert np.allclose(tab.area,tab.px*m.dx*m.dy) and np.allclose(tab.ellipse,np.pi*tab.a*tab.b)
            w.pick(0,0);assert w.selected>0
        if save:
            with np.load(D/k/f'section{z}.npz') as f:assert np.array_equal(l,unpack(f,'instances')*(unpack(f,'state')==1))
            dst=A/f'export_{k}_{z}';dst.mkdir(exist_ok=True)
            w.layer.setCurrentText('Contours');app.processEvents()
            w.grab().save(str(dst/'screen.png'))
            with patch.object(QFileDialog,'getExistingDirectory',return_value=str(dst)):w.export();wait()
            p=max(dst.glob('analysis_*')) if list(dst.glob('analysis_*')) else None
            path=next(p.rglob('run.json')).parent
            assert np.array_equal(np.load(path/'layers.npz')['measured'],l)
            assert np.allclose(pd.read_csv(path/'measurements.csv').area,tab.area)
            assert json.loads((path/'run.json').read_text())['meta']['key']==k
            w.noise.setValue(1);assert not w.exportBtn.isEnabled()
    def volume(f):
        w.key.setCurrentText('C2_AF555');w.volume.setChecked(True);w.z.setValue(112);w.filtering.setCurrentText(f)
        w.start();wait();a=w.data
        assert a['meta']['volume'] and a['raw'].shape==(25,384,384)
        assert np.isclose(a['meta']['dz'],cat['C2_AF555'].dz)
        if f=='blind':
            for key in ['Raw','Contours','Networks']:w.layer.setCurrentText(key);app.processEvents()
            w.grab().save(str(A/'volume.png'))
    def gl():
        s=QOffscreenSurface();s.create();c=QOpenGLContext()
        assert c.create() and c.makeCurrent(s),'offscreen OpenGL unavailable'
        c.doneCurrent();w.tabs.setCurrentIndex(1);w.render3d();app.processEvents();assert w.gl.isValid()
        assert w.gl.grabFramebuffer().save(str(A/'gl.png'))
    try:
        for k,z in zip(cat,Z):test(k,lambda:plane(k,z,save=True))
        w.mode.setCurrentIndex(1)
        test('Z navigation',lambda:plane('C3_AF555',360))
        for f in ['none','median','average','gaussian','bilateral','clahe','blind']:test('filter '+f,lambda:plane('C3_AF555',245,filtering=f,noise=5))
        for method in B.METHODS:
            if method!='Modular':test(method,lambda:plane('C3_AF555',217,method))
        for f in ['blind','none','median','gaussian','shield']:test('3D '+f,lambda:volume(f))
        test('OpenGL',gl)
    finally:w.close()
if __name__=='__main__':desktop()
