"""Native Qt regression for label-order invariance and GL camera interaction."""
from studio.workstation import *
from studio.qa_runs import A,unpack
from unittest.mock import patch
def run():
    app=QApplication([]);w=Studio()
    w.setWindowFlag(Qt.Tool,True);w.setAttribute(Qt.WA_ShowWithoutActivating,True);w.setWindowOpacity(0);w.resize(1440,920);w.show()
    def wait(t=.35):
        end=time.monotonic()+t
        while time.monotonic()<end or (w.job and w.job.isRunning()):app.processEvents();time.sleep(.02)
        for _ in range(10):app.processEvents()
        assert not w.error,w.error
    try:
        w.key.setCurrentText('C1_DsRed');w.start();wait()
        a=w.data;ids=a['instances'];w.layer.setCurrentText('Contours');wait()
        flip=lambda x:np.where(x>0,x.max()+1-x,0)
        old=lambda x:x!=cv2.erode(x.astype('f'),np.ones((3,3),'B'))
        l=np.zeros((20,30),'i');l[3:17,2:15]=1;l[3:17,15:28]=2
        assert np.any(old(l)!=old(flip(l))) and np.array_equal(contour_pixels(l),contour_pixels(flip(l)))
        assert contour_pixels(l)[3:17,14:16].all()
        before=after=0
        for k,z in [('C1_DsRed',0),('C1_Bright',0),('C2_AF555',52),('C3_AF555',217)]:
            with np.load(D/k/f'section{z}.npz') as f:x=unpack(f,'instances')
            before+=int(np.sum(old(x)!=old(flip(x))))
            after+=int(np.sum(contour_pixels(x)!=contour_pixels(flip(x))))
        assert after==0
        alpha=w.opacity.value()/100;base=cv2.cvtColor(display(a['raw'],w.gain.value()/100),cv2.COLOR_GRAY2RGB)
        right=base.copy();right[contour_pixels(ids)]=(64,255,194)
        assert np.array_equal(w.right.img.image,cv2.addWeighted(base,1-alpha,right,alpha,0))
        w.grab().save(str(A/'corrected.png'))
        with patch.object(QFileDialog,'getExistingDirectory',return_value=str(A)):w.export();wait()
        path=next(max(A.glob('analysis_*')).rglob('layers.npz'))
        assert np.array_equal(np.load(path)['measured'],a['measured'])
        (A/'contours.json').write_text(json.dumps(dict(old=before,new=after,export=str(path))))
        print('contour PASS',before,after,flush=True)
        w.key.setCurrentText('C2_AF555');w.volume.setChecked(True);w.z.setValue(112);w.start();wait()
        w.tabs.setCurrentIndex(1);w.voltype.setCurrentIndex(6);w.render3d();wait(.9)
        assert w.gl.isValid()
        b=w.gl.grabFramebuffer();assert not b.isNull() and b.save(str(A/'gl1.png'))
        w.gl.orbit(35,12);wait(.6)
        c=w.gl.grabFramebuffer();assert c!=b and c.save(str(A/'gl2.png'))
        print('Windows GL PASS',flush=True)
    finally:w.close()
if __name__=='__main__':run()
