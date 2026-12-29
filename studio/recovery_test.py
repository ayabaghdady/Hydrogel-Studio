from studio.app import *
out=R/'studio/recovery';out.mkdir(exist_ok=True)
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
    w.key.setCurrentText('C1_DsRed');w.method.setCurrentText('ML recovery')
    go()
    for name in ['Added','Declined','Rim score','Measured']:
        w.layer.setCurrentText(name);shot(name.replace(' ','_'))
    assert w.data['added'].shape==w.data['raw'].shape
    print(B.export(w.data,out))
    w.key.setCurrentText('C3_AF555');w.z.setValue(217);w.nav.setCurrentRow(4)
    w.filtering.setCurrentText('shield');w.noise.setValue(5);go()
    assert w.data['meta']['filtering']=='shield'
    w.layer.setCurrentText('Networks');shot('networks')
    w.tabs.setCurrentIndex(1);w.voltype.setCurrentIndex(2);w.clip.setValue(62);w.render3d();wait(.7);shot('volume')
    assert w.gl.isValid()
    print(B.export(w.data,out));print('PASS')
finally:w.close()
