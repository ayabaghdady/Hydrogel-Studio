from studio.workstation import *
app=QApplication([])
w=Studio();w.resize(1440,920);w.show()
def wait(seconds):
    until=time.monotonic()+seconds
    while time.monotonic()<until:app.processEvents();time.sleep(.02)
def capture(tag):
    wait(.4);assert w.grab().save(str(D/(tag+'.png')));print(tag,w.status.text(),flush=True)
def go():
    w.start()
    while w.job.isRunning():wait(.15)
    wait(.4);assert not w.error,w.error
    assert w.exportBtn.isEnabled()
try:
    w.key.setCurrentText('C1_DsRed');assert not w.volume.isEnabled()
    go();w.layer.setCurrentText('Contours');capture('sections')
    w.pick(0,0);assert w.selected>0
    w.noise.setValue(5);assert not w.exportBtn.isEnabled()
    w.mode.setCurrentIndex(1);w.method.setCurrentText('Local evidence');go()
    w.layer.setCurrentText('Added');capture('addition')
    w.key.setCurrentText('C2_AF555');w.nav.setCurrentRow(4);w.full.setChecked(True);go()
    w.layer.setCurrentText('Networks');capture('orthogonal')
    w.tabs.setCurrentIndex(1);w.clip.setValue(60);w.render3d();wait(.7);assert w.gl.isValid();capture('global');w.voltype.setCurrentIndex(6);w.opacity.setValue(95);w.render3d();wait(.9);capture('surface');assert not w.error
    w.tabs.setCurrentIndex(2);w.column.setCurrentText('volume_um3');capture('table')
    w.nav.setCurrentRow(8);w.source.setCurrentText('Release / scores');capture('scores_view')
    print('PASS')
finally:w.close()
