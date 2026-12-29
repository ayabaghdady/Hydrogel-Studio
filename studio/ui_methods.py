import os
os.environ['QT_QPA_PLATFORM']='offscreen'
from studio.interface import *
import hashlib
app=QApplication([]);print(fonts(app))
w=Front();w.show();w.nav.setCurrentRow(3);w.key.setCurrentText('C1_DsRed')
rows=[];errors=[]
sys.excepthook=lambda *a:errors.append(traceback.format_exception(*a))
for method in B.METHODS:
    w.method.setCurrentText(method);assert not w.exportBtn.isEnabled()
    w.start();n=0
    while w.job.isRunning():app.processEvents();time.sleep(.03);n+=1
    for _ in range(10):app.processEvents()
    if errors:print(errors);errors.clear()
    if w.error or not w.valid:print('ERROR',method,w.error);continue
    a=w.data;assert a['meta']['method']==method
    digest=hashlib.sha256(a['measured'].tobytes()).hexdigest()
    rows.append(dict(method=method,count=len(a['table']),sha256=digest,ticks=n))
    print(method,len(a['table']),n,flush=True)
    pd.DataFrame(rows).to_csv(OUT/'methods.csv',index=False)
    if method=='Modular':w.grab().save(str(OUT/'offscreen.png'))
w.close()
