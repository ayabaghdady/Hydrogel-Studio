from studio.app import *
out=R/'studio/tests';out.mkdir(exist_ok=True)
app=QApplication([])
w=Window();w.resize(1540,960);w.show()
def wait(seconds):
    until=time.monotonic()+seconds
    while time.monotonic()<until:
        app.processEvents();time.sleep(.02)
def shot(name):
    wait(.4)
    assert w.grab().save(str(out/(name+'.png')))
    print(name,w.status.text(),flush=True)
def go():
    w.start()
    while w.job.isRunning():wait(.1)
    wait(.4)
    assert not getattr(w,'error',''),w.error
    assert w.data is not None
    print(w.data['summary'],flush=True)
try:
    w.tabs.setCurrentIndex(4);shot('overview')
    for k in w.catalog:w.key.setCurrentText(k);assert w.z.maximum()==w.catalog[k]['Z']-1
    w.key.setCurrentText('C1_DsRed');w.method.setCurrentText('Modular')
    go();shot('microscopy')
    w.pick(0,0);assert w.selected>0
    w.tabs.setCurrentIndex(2);w.column.setCurrentText('area');shot('measurements')
    print(B.export(w.data,out),flush=True)
    w.key.setCurrentText('C2_AF555');w.z.setValue(112);w.nav.setCurrentRow(4);w.volume.setChecked(True);w.noise.setValue(5);w.mode.setCurrentIndex(1)
    go();w.layer.setCurrentText('Quality');shot('sections')
    print(B.export(w.data,out),flush=True)
    w.tabs.setCurrentIndex(1);w.voltype.setCurrentIndex(1);w.render3d();wait(1);shot('volume')
    print('GL',w.gl and w.gl.isValid(),flush=True)
    w.start();w.stop()
    while w.job.isRunning():wait(.2)
    wait(.2);print('cancel',w.status.text(),flush=True)
    assert 'Cancelled' in w.status.text()
    w.nav.setCurrentRow(5);w.key.setCurrentText('C1_Bright');w.noise.setValue(0)
    go();assert w.data['probability'] is not None
    shot('ml')
    for layer in ['Ellipses','Markers','Contours','Measured','Region','Boundary','Processed','Uncertainty']:
        w.layer.setCurrentText(layer);wait(.05)
    print('PASS')
finally:w.close()
