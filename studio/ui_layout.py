"""Hidden Windows layout and navigation checks, with the same Qt font path as desktop."""
import os
os.environ['QT_QPA_PLATFORM']='offscreen'
from studio.interface import *
app=QApplication([]);font=fonts(app);w=Front();w.show()
errors=[];sys.excepthook=lambda *a:errors.append(traceback.format_exception(*a))
rows=[]
for i in range(len(pages)):
    w.nav.setCurrentRow(i);w.previewTimer.stop()
    for x,y in [(1280,720),(1366,768),(1440,900),(1920,1080)]:
        w.resize(x,y)
        for _ in range(4):app.processEvents()
        assert not errors,errors
        assert (w.width(),w.height())==(x,y),(i,w.width(),w.height())
        for control in [w.nav,w.stack,w.head,w.runBtn,w.status,w.exportBtn,w.title]:
            if control.isVisible():
                pos=control.mapTo(w,QPoint(0,0))
                assert w.rect().contains(QRect(pos,control.size())),(i,control,pos)
        rows.append(dict(page=pages[i],width=x,height=y,font=font,space=w.stack.height()))
w.present.click();app.processEvents()
for i in [1,2,3,4,5,6,8,9]:
    assert w.nav.currentRow()==i
    w.previewTimer.stop();w.step(1)
w.previewTimer.stop();w.present.click()
assert not errors,errors
pd.DataFrame(rows).to_csv(OUT/'layouts.csv',index=False)
print('Passed',len(rows),'layouts and guided navigation')
w.close()
