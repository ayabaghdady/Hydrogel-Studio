"""Hydrogel Analysis Studio desktop. Start with python studio/app.py."""
import sys, time, traceback, logging
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'src'),str(ROOT/'studio')]
import numpy as np, pandas as pd, cv2
from PySide6.QtWidgets import *
from PySide6.QtCore import *
from PySide6.QtGui import QColor,QDesktopServices
import pyqtgraph as pg
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
pg.setConfigOptions(imageAxisOrder='row-major',background='#080f19',foreground='#D8E6FA')
R=ROOT/'results'
STYLE="""
QWidget{background:#0C1421;color:#E7EFF7;font:10pt 'Segoe UI';}
QLabel{background:transparent;}
QLabel#heading{font:600 17pt 'Segoe UI';}
QLabel#muted{color:#9BB3CA;}
QLabel#cyan{color:#49D5C5;font-weight:bold;}
QLabel#warn{color:#E9BC72;}
QComboBox,QSpinBox,QDoubleSpinBox,QPushButton,QListWidget,QTableView,QHeaderView::section,QTabBar::tab{background:#19283B;border:1px solid #293C54;border-radius:5px;padding:6px;selection-background-color:#17504F;}
QPushButton:hover,QTabBar::tab:selected{background:#264059;}
QListWidget{padding:3px;border:none;}
QListWidget::item{padding:10px 6px;border-radius:5px;}
QListWidget::item:selected{background:#14504F;color:#8EF4E7;}
QPushButton#primary{background:#24B5A5;color:#061722;font-weight:bold;padding:10px;}
QPushButton:disabled,QComboBox:disabled{color:#8090a2;background:#162131;}
QSlider::groove:horizontal{background:#2C405A;height:5px;}
QSlider::sub-page:horizontal{background:#24B5A5;}
QSlider::handle:horizontal{background:#C2F6F0;width:11px;margin:-4px 0;border-radius:5px;}
QTableView{gridline-color:#26394D;padding:0;}
QToolTip{background:#19283B;color:#FFF;}
QSplitter::handle{background:#233348;}
QProgressBar::chunk{background:#24B5A5;}
"""
def label(s,role=''):
    w=QLabel(s);w.setObjectName(role);return w
def box(*items,vertical=False):
    w=QWidget();l=(QVBoxLayout if vertical else QHBoxLayout)(w)
    l.setContentsMargins(0,0,0,0);l.setSpacing(8)
    for i in items:
        if i is None:l.addStretch()
        else:l.addWidget(i)
    return w
def combo(items):
    w=QComboBox();w.addItems(list(items));w.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon);w.setMinimumContentsLength(8);return w
def button(s,fn):
    w=QPushButton(s);w.clicked.connect(lambda:fn());return w
def slider(high,value):
    w=QSlider(Qt.Horizontal);w.setRange(0,high);w.setValue(value);return w
class Job(QThread):
    ready=Signal(object)
    failed=Signal(str)
    def __init__(self,fn):
        super().__init__();self.fn=fn
    def run(self):
        try:
            result=self.fn(self.isInterruptionRequested)
            if not self.isInterruptionRequested():self.ready.emit(result)
        except InterruptedError:return
        except Exception:
            self.failed.emit(traceback.format_exc())
class View(pg.GraphicsLayoutWidget):
    tapped=Signal(int,int)
    def __init__(self):
        super().__init__()
        self.setMinimumSize(125,110)
        self.v=self.addViewBox(lockAspect=True,invertY=True)
        self.img=pg.ImageItem();self.v.addItem(self.img)
        self.cursor=[pg.InfiniteLine(angle=a,pen='#FBD083') for a in (90,0)]
        for w in self.cursor:self.v.addItem(w,ignoreBounds=True);w.hide()
        self.scene().sigMouseClicked.connect(self.click)
        self.bar=None
    def click(self,event):
        p=self.v.mapSceneToView(event.scenePos())
        if event.button()==Qt.LeftButton:self.tapped.emit(int(p.x()),int(p.y()))
    def cross(self,x,y):
        for i,v in zip(self.cursor,[x,y]):i.setValue(v+.5);i.show()
    def show_data(self,a,dx,ratio=1):
        self.img.setImage(a,autoLevels=False,levels=(0,255))
        self.v.setAspectLocked(True,ratio)
        size=10**np.floor(np.log10(a.shape[1]*dx/4))
        if self.bar is None:
            self.bar=pg.ScaleBar(size=size/dx,suffix=' µm',offset=(-18,-18),brush='#ffffff')
            self.bar.setParentItem(self.v)
        self.bar.size=size/dx;self.bar.text.setText(f'{size:g} µm');self.bar.updateBar()
def contour_pixels(ids):
    """Mark both inner edges at contacting IDs, independent of ID ordering."""
    lab=ids.astype('f')
    window=np.ones((3,3),'B')
    low=cv2.erode(lab,window,borderType=cv2.BORDER_CONSTANT,borderValue=0)
    high=cv2.dilate(lab,window,borderType=cv2.BORDER_CONSTANT,borderValue=0)
    return (ids>0)&(low!=high)
def display(a,gain):
    l,h=np.percentile(a[::4,::4],[.3,99.7])
    return np.clip((a.astype('f')-l)*255*gain/max(h-l,1),0,255).astype('B')
def overlay(base,ids,alpha,selected=0):
    lut=np.random.default_rng(900).integers(65,255,(4096,3),dtype='B')
    colors=lut[ids.astype('i')%4096]
    dest=cv2.addWeighted(base,1-alpha,colors,alpha,0);dest[ids==0]=base[ids==0]
    if selected:dest[ids==selected]=(255,240,141)
    return dest

from studio import backend as B
class Window(QMainWindow):
    progress=Signal(int)
    def __init__(self):
        super().__init__()
        self.setWindowTitle('HYDROGEL ANALYSIS STUDIO   /   2D & 3D Pore Intelligence')
        self.resize(1450,905);self.setStyleSheet(STYLE)
        self.catalog=B.catalog();self.job=self.data=self.prev=self.gl=None
        self.error='';self.selected=0
        self.nav=QListWidget();self.nav.addItems(['Overview','Dataset explorer','Preprocessing','2D analysis','3D explorer','ML intelligence','Morphometry','Noise & robustness','Validation center','Reports & export'])
        self.nav.setMinimumHeight(395);self.nav.setCurrentRow(3)
        self.mode=combo(['Quick analysis','Advanced research'])
        self.mode.setCurrentIndex(1)
        self.status=label('Ready','muted');self.status.setWordWrap(True)
        side=box(label('◈   HYDROGEL','cyan'),label('Analysis Studio','heading'),label('2D & 3D Pore Intelligence','muted'),self.mode,self.nav,label('●  Experimental','warn'),label('Native accuracy unknown','muted'),vertical=True)
        side.setFixedWidth(190)
        self.key=combo(self.catalog);self.z=slider(1,0);self.zInfo=label('Z 0','cyan')
        self.volume=QCheckBox('3D ROI')
        self.runBtn=button('▶   Run analysis',self.start);self.runBtn.setObjectName('primary')
        self.cancel=button('Cancel',self.stop);self.cancel.setEnabled(False)
        self.meta=label('','muted')
        head=box(self.key,self.volume,self.zInfo,self.z,self.runBtn,self.cancel)
        self.method=combo(B.METHODS);self.method.setCurrentText('Modular')
        self.filtering=combo(['blind','none','median','gaussian','average','bilateral','clahe','shield'])
        self.filtering.model().item(7).setEnabled(False)
        self.seed=QSpinBox();self.seed.setRange(0,999999);self.seed.setValue(42)
        self.size=QSpinBox();self.size.setRange(3,15);self.size.setSingleStep(2)
        self.noise=slider(50,0);self.noise.setMinimumWidth(55);self.nInfo=label('0%','cyan')
        self.noise.valueChanged.connect(lambda i:self.nInfo.setText(f'{i}%'))
        self.options=box(label('Method'),self.method,label('Filter'),self.filtering,label('Window'),self.size,label('Impulse'),self.noise,self.nInfo,label('Seed'),self.seed,button('Sweep',lambda:self.start(True)))
        self.options.setToolTip('Run to apply settings. Window applies to configurable filters. Sweep uses seven rates including clean.')
        self.tabs=QTabWidget()
        self.left,self.right,self.xz,self.yz=[View() for _ in range(4)]
        self.right.v.setXLink(self.left.v);self.right.v.setYLink(self.left.v)
        for w in [self.left,self.right]:w.tapped.connect(self.inspect)
        self.xz.tapped.connect(lambda x,z:self.jump(x,self.y,z))
        self.yz.tapped.connect(lambda y,z:self.jump(self.x,y,z))
        self.layer=combo(['Instances','Contours','Measured','Ellipses','Region','Markers','Boundary','Quality','Processed','Noisy','Probability','Uncertainty','Added','Declined','Rim score','Networks'])
        self.reference=combo(['Native','Noisy','Processed','Previous instances','Clean measured'])
        self.opacity=slider(100,65);self.gain=slider(250,100);self.gain.setMinimum(5)
        self.opacity.sliderReleased.connect(self.repaint_data);self.gain.sliderReleased.connect(self.repaint_data)
        for c in [self.layer,self.reference]:c.currentTextChanged.connect(self.repaint_data)
        self.slice=slider(1,0);self.slice.valueChanged.connect(self.repaint_data)
        self.slice.hide()
        self.pixel=label('Click an image to inspect a pixel or select an instance','muted')
        self.stats=label('','cyan');self.stats.setWordWrap(True)
        toolbar=box(self.reference,self.layer,label('Opacity'),self.opacity,label('Display gain'),self.gain,button('Fit',self.fit))
        self.pair=QSplitter();self.pair.addWidget(self.left);self.pair.addWidget(self.right)
        self.orthos=box(self.xz,self.yz);self.orthos.setFixedHeight(146);self.orthos.hide()
        self.tabs.addTab(box(toolbar,self.pair,self.slice,self.orthos,self.pixel,vertical=True),'Microscopy')
        self.voltype=combo(['Instances','Material','Frame connected','Unresolved','Native signal','Selection'])
        self.clip=slider(100,100)
        self.holder=box(label('Run a stack ROI, then render the reconstruction.','muted'),vertical=True)
        tools=box(self.voltype,label('Z clip'),self.clip,button('Render',self.render3d))
        tools.setFixedHeight(40)
        self.tabs.addTab(box(tools,self.holder,vertical=True),'Volume')
        self.table=self.grid();self.column=combo([])
        self.figure=Figure(facecolor='#0C1421',tight_layout=True);self.canvas=FigureCanvasQTAgg(self.figure);self.canvas.setMinimumHeight(140)
        self.column.currentTextChanged.connect(self.plot)
        self.table.cellClicked.connect(self.pick)
        split=QSplitter(Qt.Vertical);split.addWidget(self.table);split.addWidget(self.canvas)
        self.tabs.addTab(box(box(label('Distribution'),self.column,button('Save plot',self.saveplot)),split,vertical=True),'Morphometry')
        self.files=B.tables();self.source=combo(self.files);self.validation=self.grid()
        self.source.currentTextChanged.connect(self.audit)
        self.charts={f'{p.parent.name} · {p.stem}':p for group in ('studio/recovery','studio/science','studio/volume','detection_audit') for p in (R/group).glob('*.png')}
        self.chart=combo(self.charts)
        self.tabs.addTab(box(self.source,self.validation,box(label('Scientific figures'),self.chart,button('Open plot',self.openchart)),vertical=True),'Validation')
        self.info=QTextBrowser();self.info.setOpenExternalLinks(True);self.tabs.addTab(self.info,'Overview')
        self.exportBtn=button('Export results…',self.export)
        self.bar=QProgressBar();self.bar.setFixedWidth(112);self.progress.connect(self.bar.setValue)
        main=box(head,self.meta,self.options,self.stats,self.tabs,box(self.bar,self.status,None,self.exportBtn),vertical=True)
        shell=box(side,main);shell.layout().setContentsMargins(15,14,15,14);shell.layout().setSpacing(18);self.setCentralWidget(shell)
        self.nav.currentRowChanged.connect(self.page)
        self.key.currentTextChanged.connect(self.dataset)
        self.volume.toggled.connect(self.methods)
        self.z.valueChanged.connect(lambda v:self.zInfo.setText(f'Z  {v}'))
        self.mode.currentIndexChanged.connect(self.modechange)
        self.filtering.currentIndexChanged.connect(self.window_setting)
        self.volume.toggled.connect(self.window_setting)
        self.dataset();self.audit();self.dashboard();self.window_setting()
    def window_setting(self,*_):
        self.size.setEnabled(not self.volume.isChecked() and self.filtering.currentText() not in ('blind','none'))
        self.size.setToolTip('Odd pixel window (CLAHE grid size). Disabled for fixed volume filters, blind and none.')
    def dashboard(self):
        gates=pd.read_csv(R/'modular_audit/gates.csv')
        self.info.setHtml(f"""<h1>Acquisition overview</h1><h2 style="color:#24B5A5">{sum(t['Z'] for t in self.catalog.values())} native planes · {len(self.catalog)} channels</h2>
        {pd.DataFrame(self.catalog).T[['X','Y','Z','channel','dx','dz','peak']].to_html(border=0)}
        <h2>Modular baseline · {gates.passed.sum()} / {len(gates)} expanded checks passed</h2>
        <p>These are development checks. Biological accuracy is unknown. Sparse C1 strokes are training evidence only.</p>
        <p>Methods available · {', '.join(B.METHODS)}</p><p>Frozen regression and native stability are listed separately in Validation.</p>
        <h3>Recommended reference · Modular 2D</h3><p>Recovery and ML recovery are experimental. In 3D select shield for reconciled slabs. Open paths include crop truncation. No production acceptance.</p>
          <h3>Experiment folders by last modification</h3>{'<br>'.join(p.name for p in sorted([p for p in R.iterdir() if p.is_dir()],key=lambda p:p.stat().st_mtime,reverse=True)[:8])}""")
    def grid(self):
        w=QTableWidget();w.setEditTriggers(QAbstractItemView.NoEditTriggers);w.setSelectionBehavior(QAbstractItemView.SelectRows);return w
    def fill(self,w,d):
        w.clear();w.setColumnCount(len(d.columns));w.setRowCount(min(2000,len(d)));w.setHorizontalHeaderLabels(list(map(str,d.columns)))
        for i,row in enumerate(d.head(2000).itertuples(index=False,name=None)):
            for j,v in enumerate(row):
                w.setItem(i,j,QTableWidgetItem(('—' if np.isnan(v) else f'{v:.5g}') if isinstance(v,float) else str(v)))
        w.resizeColumnsToContents()
        w.setToolTip(f'{len(d)} records · preview limited to 2000 rows')
    def openchart(self):
        if self.chart.currentText() in self.charts:
            dlg=QDialog(self);dlg.setWindowTitle(self.chart.currentText());dlg.resize(1050,760)
            v=pg.GraphicsLayoutWidget();QVBoxLayout(dlg).addWidget(v)
            from PIL import Image
            view=v.addViewBox(lockAspect=True,invertY=True)
            with Image.open(self.charts[self.chart.currentText()]) as image:view.addItem(pg.ImageItem(np.asarray(image.convert('RGB'))))
            view.autoRange();dlg.exec()
    def audit(self):
        if self.source.currentText()=='Current run':self.fill(self.validation,self.summary)
        if self.source.currentText() in self.files:
            try:self.fill(self.validation,pd.read_csv(self.files[self.source.currentText()],nrows=2000))
            except Exception as e:self.status.setText(str(e))
    def dataset(self):
        m=self.catalog[self.key.currentText()];self.z.setMaximum(m['Z']-1);self.z.setValue(m['Z']//2)
        if m['Z']==1:self.volume.setChecked(False)
        self.volume.setEnabled(m['Z']>1)
        self.meta.setText(f"Source    {m['X']} × {m['Y']}   ·   {m['Z']} planes    |    XY {m['dx']:.4g} × {m['dy']:.4g} µm    ·    ΔZ {m['dz'] if m['Z']>1 else '—'} µm    ·    Peak {m['peak']}    |    Run to refresh")
    def methods(self):
        if self.volume.isChecked():self.method.setCurrentText('Studio')
        elif self.mode.currentIndex()==0:self.method.setCurrentText('Modular')
        self.method.setEnabled(not self.volume.isChecked())
        for i in range(4,7):self.filtering.model().item(i).setEnabled(not self.volume.isChecked())
        self.filtering.model().item(7).setEnabled(self.volume.isChecked())
        if self.volume.isChecked() and self.filtering.currentIndex() in (4,5,6) or not self.volume.isChecked() and self.filtering.currentIndex()==7:self.filtering.setCurrentIndex(0)
    def modechange(self,i):
        self.options.setVisible(bool(i))
        if not i:self.noise.setValue(0);self.filtering.setCurrentIndex(0);self.method.setCurrentText('Studio' if self.volume.isChecked() else 'Modular')
    def page(self,i):
        self.tabs.setCurrentIndex({0:4,6:2,8:3}.get(i,0))
        if i in (2,5,7):self.mode.setCurrentIndex(1)
        if i in (3,5):self.volume.setChecked(False)
        if i==4:
            if self.volume.isEnabled():self.volume.setChecked(True)
            else:self.status.setText('Select AF555 for volumetric analysis.')
        if i==5:
            for m in B.METHODS:
                if 'ml' in m.lower():self.method.setCurrentText(m)
            self.layer.setCurrentText('Probability')
            self.status.setText('Synthetic-trained candidate screen · native transfer failed · experimental only')
        if i==9:self.export()
        self.layer.setCurrentText({2:'Processed',5:'Probability',7:'Noisy'}.get(i,'Instances'))

    def submit(self,fn,callback):
        if self.job and self.job.isRunning():return
        self.error='';self.runBtn.setEnabled(False);self.cancel.setEnabled(True);self.bar.setValue(0);self.status.setText('Processing…')
        self.stopped=False;self.job=Job(fn);self.job.ready.connect(callback);self.job.failed.connect(self.fail);self.job.finished.connect(self.end);self.job.start()
    def fail(self,e):
        self.error=e;logging.error(e);self.status.setText(e.strip().splitlines()[-1][:95]);self.status.setToolTip(e)
    def end(self):
        if self.stopped:self.status.setText('Cancelled · previous results retained')
        self.runBtn.setEnabled(True);self.cancel.setEnabled(False)
    def stop(self):
        if self.job and self.job.isRunning():self.stopped=True;self.job.requestInterruption();self.status.setText('Cancel requested · waiting for current step')
    def closeEvent(self,e):
        if self.job and self.job.isRunning():self.stop();e.ignore()
    def start(self,sweep=False):
        args=dict(key=self.key.currentText(),z=self.z.value(),volume=self.volume.isChecked(),method=self.method.currentText(),filtering=self.filtering.currentText(),seed=self.seed.value(),size=self.size.value()|1)
        rates=[0,1,5,10,20,30,50] if sweep else [self.noise.value()]
        def worker(cancel):
            rows=[];t=time.perf_counter()
            for i,r in enumerate(rates):
                if cancel():return
                result=B.run(**args,noise=r,cancel=cancel,progress=lambda j:self.progress.emit(int((i*100+j)/len(rates))))
                rows.append(dict(result['summary'],impulse_percent=r))
            return result,args|dict(noise=rates[-1]),time.perf_counter()-t,pd.DataFrame(rows)
        self.submit(worker,self.receive)
    def receive(self,bundle):
        try:
            d,c,t,rows=bundle
            self.prev=None
            if self.data and all(c[k]==self.config[k] for k in ('key','z','volume')):self.prev=self.data['instances']
            self.data=d;self.config=c;self.summary=rows;self.selected=0
            v=d['raw'];self.y,self.x=[i//2 for i in v.shape[-2:]]
            self.slice.blockSignals(True);self.slice.setMaximum(len(v)-1 if v.ndim==3 else 0);self.slice.setValue(c['z']-d['meta']['z0']);self.slice.blockSignals(False)
            for w in [self.slice,self.orthos]:w.setVisible(v.ndim==3)
            for w in [self.left,self.right]:
                for a in w.cursor:a.hide()
            if self.gl:self.gl.clear()
            self.stats.setText(f"{c['key']}   ·   Z {c['z']}   /   {c['method']}   ·   {c['noise']}%   ·   {c['filtering']}    |    {len(np.unique(d['region'][d['region']>0]))} region IDs    ·    {len(np.unique(d['instances'][d['instances']>0]))} candidates    ·    {len(d['table'])} measured    ·    {t:.2f} s")
            self.fill(self.table,d['table'])
            self.column.blockSignals(True);self.column.clear();self.column.addItems(['Raw intensity']+list(d['table'].select_dtypes('number').columns));self.column.blockSignals(False)
            self.plot();self.tabs.setCurrentIndex(0)
            self.status.setText('Results ready · see Validation for run metrics');self.bar.setValue(100)
            self.pixel.setText('Click to inspect   •   Quality    teal measurable   /   amber unresolved   /   violet frame-connected')
            self.repaint_data();self.fit()
            self.fill(self.validation,rows)
            if self.source.findText('Current run')<0:self.source.addItem('Current run')
            self.source.setCurrentText('Current run')
            if len(rows)>1:self.tabs.setCurrentIndex(3)
        except Exception:self.fail(traceback.format_exc())
    def fit(self):
        for v in (self.left,self.xz,self.yz):v.v.autoRange()
    def plane(self,x):
        return x[self.slice.value()] if x.ndim==3 else x
    def repaint_data(self,*_):
        if not self.data:return
        d=self.data;m=d['meta'];gain=self.gain.value()/100;alpha=self.opacity.value()/100
        raw=self.plane(d['raw']);base=cv2.cvtColor(display(raw,gain),cv2.COLOR_GRAY2RGB)
        ref=self.reference.currentIndex()
        if ref==3 and self.prev is None:
            self.status.setText('Run another method on this field first. Showing native.');ref=0
        left=overlay(base,self.plane(self.prev if ref==3 else d['reference']),alpha) if ref>=3 else display(self.plane(d[['raw','noisy','processed'][ref]]),gain)
        key=self.layer.currentText().lower();ids=self.plane(d['instances'])
        if key in ['noisy','processed']:right=display(self.plane(d[key]),gain)
        elif key in ('probability','uncertainty'):
            if d.get('probability') is None:self.status.setText('No confidence map. Run ML candidate. Showing native.');right=base
            else:
                p=np.nan_to_num(self.plane(d['probability']));p=p if key=='probability' else 1-abs(2*p-1)
                right=cv2.applyColorMap((p*255).astype('B'),cv2.COLORMAP_VIRIDIS)[:,:,::-1].copy()
                right[~np.isfinite(self.plane(d['probability']))]=0
                self.status.setText('Candidate model · violet low, yellow high, black unscored · no biological calibration')
        elif key in ('added','declined','rim score','networks'):
            g=d.get(key.replace(' ','_'))
            if g is None:
                right=base;self.status.setText('Networks requires a volume. Added, Declined and Rim score require Recovery or ML recovery.')
            elif key=='networks':
                right=overlay(base,self.plane(g),alpha);self.status.setText('Face-connected paths by ID · exterior status unknown')
            elif key=='rim score':
                right=cv2.applyColorMap((g*255).astype('B'),cv2.COLORMAP_VIRIDIS)[:,:,::-1].copy()
                self.status.setText('Synthetic-trained boundary score · violet low, yellow high')
            else:
                right=base.copy();right[g]=(252,184,80) if key=='added' else (230,89,145)
                right=cv2.addWeighted(base,1-alpha,right,alpha,0)
                self.status.setText('Amber additions or pink declined proposal pixels · evidence only')
        elif key=='quality':
            color=np.array([[0,0,0],[36,181,165],[233,188,114],[168,118,249]],'B')[self.plane(d['state']).astype(int)]
            right=cv2.addWeighted(base,1-alpha,color,alpha,0)
        elif key=='ellipses':
            right=base.copy()
            if 'x_px' in d['table'] and raw.ndim==d['raw'].ndim:
                for r in d['table'].itertuples():
                    cv2.ellipse(right,(round(r.x_px),round(r.y_px)),(round(r.a/m['dx']),round(r.b/m['dy'])),r.angle_deg if np.isfinite(r.angle_deg) else 0,0,360,(255,195,74),2)
                right=cv2.addWeighted(base,1-alpha,right,alpha,0)
            else:self.status.setText('No planar ellipse records. Showing native.')
        elif key in ('contours','markers','boundary'):
            a=contour_pixels(ids) if key=='contours' else self.plane(d[key])>0
            if key=='markers':a=cv2.dilate(a.astype('B'),np.ones((7,7),'B'))>0
            right=base.copy();right[a]=(64,255,194);right=cv2.addWeighted(base,1-alpha,right,alpha,0)
        else:right=overlay(base,self.plane(d[key]),alpha,self.selected)
        for w,a in zip((self.left,self.right),(left,right)):w.show_data(a,m['dx'])
        if d['raw'].ndim==3:
            z=self.slice.value()
            for w,a,x,step in [(self.xz,d['raw'][:,self.y,:],self.x,m['dx']),(self.yz,d['raw'][:,:,self.x],self.y,m['dy'])]:
                w.show_data(display(a,gain),step,m['dz']/step);w.cross(x,z)
            self.left.cross(self.x,self.y);self.right.cross(self.x,self.y)
    def jump(self,x,y,z):
        self.slice.setValue(z);self.inspect(x,y)
    def inspect(self,x,y):
        if not self.data:return
        d=self.data;m=d['meta'];a=self.plane(d['raw'])
        if not (0<=x<a.shape[1] and 0<=y<a.shape[0]):return
        self.x=x;self.y=y;self.selected=int(self.plane(d['instances'])[y,x])
        st=['Material hypothesis','Measurable','Unresolved','Frame connected'][int(self.plane(d['state'])[y,x])]
        self.pixel.setText(f"X {(x+m.get('x0',0))*m['dx']:.2f} µm   Y {(y+m.get('y0',0))*m['dy']:.2f} µm   Z index {self.slice.value()+m.get('z0',0)}  ·  intensity {a[y,x]}  ·  ID {self.selected}   {st}")
        self.left.cross(x,y);self.right.cross(x,y);self.repaint_data()
        self.table.clearSelection()
        if 'id' in d['table']:
            idx=np.flatnonzero(d['table'].id==self.selected)
            if len(idx):self.table.selectRow(int(idx[0]))
    def pick(self,row,col):
        i=int(self.data['table'].iloc[row]['id']);a=self.data['instances'];idx=np.flatnonzero(a==i)
        if len(idx):
            p=np.unravel_index(idx[len(idx)//2],a.shape);self.tabs.setCurrentIndex(0);self.jump(int(p[-1]),int(p[-2]),int(p[0]) if a.ndim==3 else 0)
    def plot(self,*_):
        if not self.data:return
        self.figure.clear();ax=self.figure.subplots();ax.set_facecolor('#19283B')
        k=self.column.currentText();a=self.data['raw'].ravel() if k=='Raw intensity' else self.data['table'][k].dropna()
        ax.hist(a,bins=50,color='#24B5A5');ax.tick_params(colors='white');ax.set_title(k,color='white');self.canvas.draw_idle()
    def saveplot(self):
        path,_=QFileDialog.getSaveFileName(self,'Save plot','distribution.png','PNG (*.png)')
        if path:self.figure.savefig(path,dpi=180)
    def render3d(self):
        if not self.data or self.data['raw'].ndim!=3:self.status.setText('Run an AF555 stack ROI first.');return
        try:
            import pyqtgraph.opengl as gl
            if self.gl is None:
                self.gl=gl.GLViewWidget();self.holder.layout().itemAt(0).widget().hide();self.holder.layout().addWidget(self.gl)
            self.gl.clear();d=self.data;m=d['meta'];l=d['instances'];s=d['state']
            rgba=np.zeros(l.shape+(4,),dtype='B')
            i=self.voltype.currentIndex()
            mask=[l>0,s==0,s==3,s==2,d['raw']>0,(l==self.selected)&(l>0)][i]
            rgba[...,:3]=np.random.default_rng(77).integers(65,255,(4096,3),dtype='B')[l.astype(int)%4096] if i==0 else [42,207,192]
            rgba[...,3]=mask*self.opacity.value() if i!=4 else (d['raw'].astype('f')*self.opacity.value()/self.catalog[self.config['key']]['peak']).astype('B')
            rgba[round(len(l)*self.clip.value()/100):,...,3]=0
            item=gl.GLVolumeItem(rgba.transpose(2,1,0,3).copy(),smooth=False,glOptions='translucent')
            spacing=np.array([m['dx'],m['dy'],m['dz']]);size=spacing*l.shape[::-1]
            item.scale(*spacing);item.translate(*(-size/2));self.gl.addItem(item);self.gl.setCameraPosition(distance=float(max(size)*max(1.9,1.15*self.holder.width()/max(1,self.holder.height()))))
            self.status.setText('Drag to rotate · wheel to zoom · Ctrl+drag to pan')
        except Exception:self.fail(traceback.format_exc())
    def export(self):
        if not self.data:self.status.setText('Run an analysis before exporting.');return
        folder=QFileDialog.getExistingDirectory(self,'Export parent directory')
        if not folder:return
        path=Path(folder)/f'analysis_{time.time_ns()}';path.mkdir()
        self.right.grab().save(str(path/'viewport.png'));self.figure.savefig(path/'distribution.png')
        self.summary.to_csv(path/'run.csv',index=False)
        self.submit(lambda cancel:B.export(self.data,path),lambda _:self.status.setText(f'Saved to {path}'))
if __name__=='__main__':
    logging.basicConfig(filename=R/"studio/studio.log",level=logging.INFO);app=QApplication(sys.argv);window=Window();window.show();QTimer.singleShot(100,window.start);sys.exit(app.exec())
