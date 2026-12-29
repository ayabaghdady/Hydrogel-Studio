"""Redirect UI regression evidence to a separate submission directory."""
from pathlib import Path
import sys
which=sys.argv[1]
src=Path('studio/ui_'+which+'.py').read_text(encoding='utf-8-sig')
if which=='freeze':
    src=src.replace("p=R/'frontend'","p=R/'polish'").replace("p/'checkpoint.zip'","R/'frontend/checkpoint.zip'").replace("Path('studio/interface.py'),","Path('studio/interface.py'),Path('studio/polish.py'),Path('studio/polish_check.py'),")
else:
    src=src.replace('from studio.interface import *',"from studio.interface import *\nOUT=R/'studio/polish'")
    if which=='check':
        src=src.replace("shot('detection')","shot('detection');w.toggle_focus();tick();assert w.isFullScreen();shot('focus');w.escape();tick()")
        src=src.replace("page(4);go();shot('comparison')","page(4);go()\n    for j in [0,2,3,4,5,1]:w.compareMetric.setCurrentIndex(j);tick(.08)\n    shot('comparison')")
        src=src.replace("w.pick(0,0);assert","w.pick(0,0);shot('selected');assert")
        src=src.replace("shot('volume')","shot('volume');data=w.data;w.voltype.setCurrentIndex(9);w.render3d();tick(.5);assert w.data is data and w.gl.isValid() and not w.error;shot('enclosed')")
        src=src.replace("shot('noise')","assert all(v.isVisible() for v in w.noiseViews);shot('noise')")
        src=src.replace("shot('selected')","assert w.tabs.currentIndex()==2 and w.locate.isEnabled();shot('selected')")
        src=src.replace("print('PASS')","print('PASS');(OUT/'pages_passed.txt').write_text('11 pages, 5 acquisitions, C1 DsRed mask hash, 6 comparison metrics, fullscreen, matched 10% noise, export, GL and tracks passed')")
exec(compile(src,which,'exec'))
