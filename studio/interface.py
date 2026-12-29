"""Presentation shell over the unchanged Hydrogel analysis service."""
import os,sys
# Windows Qt offscreen ships an empty font database and a Latin-only box engine.
# Use native DirectWrite on a non-mapped window for screenshot runs instead.
hidden_capture=sys.platform=='win32' and os.environ.get('QT_QPA_PLATFORM') in ('offscreen','minimal')
if hidden_capture:os.environ['QT_QPA_PLATFORM']='windows'
from studio.workstation import *
from studio import polish as ui
from PySide6.QtGui import QFontDatabase,QFont,QFontMetrics,QIcon,QPixmap,QImage,QPainter,QShortcut,QKeySequence
from PySide6.QtSvg import QSvgRenderer
from matplotlib import get_data_path
import shutil
F=D.parent/'definitive'
OUT=D.parent/'frontend'
TITLE='Hydrogel Studio — Intelligent Morphometric Analysis'
pages=['Overview','Dataset explorer','Preprocessing','Pore detection','Compare methods','Morphometry','Noise laboratory','AI models','3D explorer','Validation','Export center']
tips=['Intelligent Morphometric Analysis','Inspect calibrated native microscopy. Scroll to zoom and drag to pan.','Compare native and processed intensities on the same field.','Recommended method: Modular with blind filtering. Click a section to inspect it.','Matched inputs and seeds. A larger count can indicate fragmentation.','Explore measured sections. Select a row to locate its contour.','Compare with the same method on clean data. The error limit is 10%.','Research models only. Modular led the synthetic object comparison.','Explore native stacks. Linked 2D sections are hypotheses, distinct from voxel components.','Synthetic truth and native repeatability are separate. Biological accuracy is unknown.','Save scientific layers, measurements and figures to a new folder.']
paths=['M3 3h7v7H3z M14 3h7v7h-7z M3 14h7v7H3z M14 14h7v7h-7z','M2 7l10-5 10 5-10 5z M2 12l10 5 10-5 M2 17l10 5 10-5','M3 6h5m5 0h8M3 12h11m5 0h2M3 18h3m5 0h10 M8 4h5v4H8z M14 10h5v4h-5z M6 16h5v4H6z','M19 12a7 7 0 1 1-14 0 7 7 0 1 1 14 0 M12 2v6m0 8v6M2 12h6m8 0h6','M2 4h8v16H2z M14 4h8v16h-8z','M3 20V4m0 16h18M8 16v-5m5 5V6m5 10V9','M2 12h4l3-9 5 18 3-9h5','M5 5h14v14H5z M9 9h6v6H9z M9 2v3m6-3v3M9 19v3m6-3v3M2 9h3m-3 6h3M19 9h3m-3 6h3','M3 7l9-5 9 5v10l-9 5-9-5z M3 7l9 5 9-5M12 12v10','M12 2l9 4v6q0 6-9 10-9-4-9-10V6z M8 12l3 3 6-6','M12 2v13m-5-5 5 5 5-5M4 15v6h16v-6']
def icon(i):
    p=QPixmap(44,44);p.fill(Qt.transparent);q=QPainter(p)
    QSvgRenderer(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24"><path d="{paths[i]}" stroke="#59dece" stroke-width="1.7" fill="none" stroke-linejoin="round" stroke-linecap="round"/></svg>'.encode()).render(q);q.end();p.setDevicePixelRatio(2);return QIcon(p)
def fonts(app):
    app.setStyle('Fusion')
    for f in [Path(get_data_path())/'fonts/ttf/DejaVuSans.ttf',Path('C:/Windows/Fonts/segoeui.ttf'),Path('C:/Windows/Fonts/seguisb.ttf')]:
        if f.exists():QFontDatabase.addApplicationFont(str(f))
    for name in ['Segoe UI','DejaVu Sans','Arial']:
        font=QFont(name);font.setPixelSize(14)
        if all(QFontMetrics(font).inFont(c) for c in 'Hydrogel012 µ²³×Δ°→−'):
            app.setFont(font);return name
    raise RuntimeError('No usable scientific display font found')
def card(*items):
    w=QFrame();w.setObjectName('card');l=QVBoxLayout(w);l.setSpacing(6);l.setContentsMargins(15,13,15,13)
    for it in items:l.addWidget(it)
    return w
def image(a):
    a=np.ascontiguousarray(a)
    return QPixmap.fromImage(QImage(a.data,a.shape[1],a.shape[0],a.strides[0],QImage.Format_RGB888).copy())
def chart():
    p=pg.PlotWidget(background='#101e30');p.setMinimumSize(120,80);p.showGrid(y=True,alpha=.16);return p
def metric(v,fmt='.1%'):
    return format(v,fmt) if v is not None and not pd.isna(v) else 'Undefined'
class Item(QTableWidgetItem):
    def __lt__(self,o):
        try:return float(self.text())<float(o.text())
        except ValueError:return self.text()<o.text()
class Front(Studio):
    def __init__(self):
        self.built=False
        super().__init__()
        if hidden_capture:self.setAttribute(Qt.WA_DontShowOnScreen)
        self.focusMode=False;self.setWindowTitle(TITLE);self.setWindowIcon(icon(3))
        self.setStyleSheet(self.style2.replace("10pt 'Segoe UI'",'14px "'+QApplication.font().family()+'"').replace("600 17pt 'Segoe UI'",'bold 23px "'+QApplication.font().family()+'"')+"""
        QWidget{background:#091322;color:#edf5fc}
        QLabel,QCheckBox{background:transparent}
        QCheckBox::indicator{width:13px;height:13px;background:#1a3046;border:1px solid #7691a9;border-radius:4px}
        QCheckBox::indicator:checked{background:#45dfc9;border:2px solid #216e71}
        #rail QWidget#inner,#card QWidget#inner{background:transparent}
        #rail,#card{background:#101f32;border:1px solid #21364b;border-radius:12px}
        #rail QListWidget{background:transparent;outline:0}
        QListWidget::item{padding:10px 6px;margin:1px 0}
        QListWidget::item:hover,QPushButton:hover{background:#213e56}
        QListWidget::item:selected{background:#124648;color:#92fff1}
        #metric{font-size:25px;font-weight:bold;color:#6be8d6}
        #brand{font-size:19px;font-weight:bold}
        #muted{color:#a6bdd1} #cyan{color:#5ce0cf}
        QLineEdit,QComboBox,QSpinBox,QPushButton{border:1px solid #2c435b;border-radius:6px;padding:6px;background:#15273b}
        QPushButton#primary{padding:7px 16px;background:#4edbc6;color:#062326}
        QPushButton#primary:hover{background:#88f5df}
        QPushButton:disabled{color:#728597}
        QTabWidget::pane{border:0} QTableView{background:#0e1a2a;selection-background-color:#17504f}
        QScrollBar:vertical{background:#102138;width:10px} QScrollBar::handle:vertical{background:#39556c;min-height:20px}
        """)
        shell=self.centralWidget();old=shell.layout().itemAt(0).widget();old.hide()
        self.main=shell.layout().itemAt(1).widget();l=self.main.layout();self.head=l.itemAt(0).widget()
        self.nav.currentRowChanged.disconnect();self.nav.clear();self.nav.setMinimumHeight(0);self.nav.setIconSize(QSize(19,19));self.nav.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        for i,s in enumerate(pages):QListWidgetItem(icon(i),'  '+s,self.nav)
        logo=label('');logo.setPixmap(icon(3).pixmap(30,30))
        self.present=QPushButton('Presentation mode');self.present.setCheckable(True);self.present.toggled.connect(self.demo)
        self.rail=card(box(logo,label('Hydrogel','brand'),label('Studio','cyan'),None),label('  ANALYSIS SPACE','muted'),self.nav,self.present,label('Research use  /  Local','muted'))
        self.rail.setObjectName('rail');self.rail.setFixedWidth(211);shell.layout().insertWidget(0,self.rail)
        self.title=label('','heading');self.tip=label('','muted');self.tip.setWordWrap(True)
        self.guideNav=box(button('Previous',lambda:self.step(-1)),button('Next stage',lambda:self.step(1)),button('Exit',self.present.click));self.guideNav.hide()
        l.insertWidget(0,box(box(self.title,self.tip,vertical=True),self.guideNav))
        self.mode.setCurrentIndex(1);self.runBtn.setText('Run analysis');self.runBtn.setToolTip('Run the selected backend on native microscopy')
        self.key.setMinimumContentsLength(12);self.method.setMinimumContentsLength(18)
        for delta,idx in [(1,5),(-1,4)]:self.head.layout().insertWidget(idx,button('Next' if delta>0 else 'Back',lambda d=delta:self.z.setValue(self.z.value()+d)))
        self.sweepBtn=self.options.findChild(QPushButton);self.sweepBtn.setText('Sweep 7 rates')
        self.advanced=QCheckBox('Parameters');self.advanced.toggled.connect(self.extras)
        self.options.layout().insertWidget(4,self.advanced)
        self.extras(False)
        self.rates=combo([str(n)+'%' for n in (0,1,5,10,20,30,50)])
        self.rates.currentTextChanged.connect(lambda t:self.noise.setValue(int(t[:-1])) if t else None)
        self.noise.valueChanged.connect(self.sync_rate)
        self.guide.layout().addWidget(self.rates)
        self.guide.layout().addWidget(button('Toggle filter',lambda:self.filtering.setCurrentText('blind' if self.filtering.currentText()=='none' else 'none')))
        self.tabs.setMinimumSize(0,0);self.tabs.tabBar().hide()
        self.stack=QStackedWidget();self.stack.setSizePolicy(QSizePolicy.Expanding,QSizePolicy.Ignored);self.stack.setMinimumHeight(200);l.replaceWidget(self.tabs,self.stack);self.stack.addWidget(self.tabs);l.setStretchFactor(self.stack,1)
        self.empty=card(label('Ready for analysis','heading'),label('Choose a field and select Run analysis to load its measurements.','muted'));self.stack.addWidget(self.empty)
        self.home=self.overview();self.stack.addWidget(self.home)
        self.layer.addItems(['Binary mask','Pore IDs'])
        self.bright=slider(200,100);self.bright.sliderReleased.connect(self.repaint_data)
        self.reference.setMinimumContentsLength(14)
        self.toolbar=self.tabs.widget(0).layout().itemAt(0).widget()
        for w in [label('Brightness'),self.bright,button('Reset',self.reset_view)]:self.toolbar.layout().addWidget(w)
        self.pixel.setWordWrap(True)
        self.build_tools();self.polish_tools()
        self.recent.setWordWrap(True);self.previewTimer=QTimer(self);self.previewTimer.setSingleShot(True);self.previewTimer.timeout.connect(self.preview)
        self.status.setMinimumWidth(220);self.status.setSizePolicy(QSizePolicy.Expanding,QSizePolicy.Preferred)
        self.status.setMaximumHeight(42);self.main.layout().setSpacing(6)
        self.main.layout().setStretchFactor(self.stack,1)
        self.guide.setToolTip('Use the same seed when comparing filters. The slider also accepts intermediate rates.')
        self.key.setToolTip('Each entry pairs an acquisition with its recorded channel.')
        self.advanced.setToolTip('Show the adjustable filter window.')
        self.set_tooltips()
        self.status.setText('Ready')
        self.built=True;self.nav.currentRowChanged.connect(self.page);self.nav.setCurrentRow(0)
        for key,fn in [('Esc',self.escape),('F10',self.toggle_focus),('F11',self.present.click),('Alt+Right',lambda:self.step(1)),('Alt+Left',lambda:self.step(-1))]:QShortcut(QKeySequence(key),self,activated=fn)
        self.resize(1420,810)
        self.vgain.setToolTip('Display contrast only')
        self.sweepBtn.setToolTip('Apply seven noise levels with the same method. Results are available in Validation under Current run and experiment.csv.')
    def set_tooltips(self):
        for i,s in enumerate(tips):self.nav.item(i).setToolTip(s)
        self.opacity.setToolTip('Overlay opacity. Release the slider to refresh.')
        self.method.setToolTip('Modular with blind filtering is recommended. Other methods remain available for comparison.')
        self.present.setToolTip('F10 inspects images. F11 toggles fullscreen. Alt + Left or Right changes stage. Esc exits.')
        self.rankMode.setToolTip('Native stability uses each detector’s own clean reference. It is not independent accuracy.')
    def extras(self,on):
        for i in [5,6]:self.options.layout().itemAt(i).widget().setVisible(on)
    def demo(self,on):
        if self.focusMode:self.toggle_focus()
        self.rail.setVisible(not on);self.guideNav.setVisible(on)
        if on:self.showFullScreen();self.nav.setCurrentRow(1)
        else:self.showNormal()
    def step(self,d):
        order=[1,2,3,4,5,6,8,9];i=order.index(self.nav.currentRow()) if self.nav.currentRow() in order else -1
        self.nav.setCurrentRow(order[(i+d)%len(order)])
    def overview(self):return ui.dashboard(self)
    def explore(self,k,z):
        self.key.setCurrentText(k);self.z.setValue(z);self.nav.setCurrentRow(1)

    def build_tools(self):
        self.hist=chart();self.hist.setMaximumHeight(154);self.hist.setMinimumHeight(115);self.tabs.widget(0).layout().addWidget(self.hist)
        self.previewView=View();self.previewView.setMinimumSize(140,130)
        self.viewPage=box(self.previewView,vertical=True)
        self.vgain=slider(250,100);self.vgain.setMinimum(5);self.vbright=slider(200,100)
        for w in [self.vgain,self.vbright]:w.valueChanged.connect(self.draw_preview)
        self.viewPage.layout().insertWidget(0,box(label('Brightness'),self.vbright,label('Contrast'),self.vgain,button('Reset view',self.reset_view)))
        self.stack.addWidget(self.viewPage)
        self.search=QLineEdit();self.search.setPlaceholderText('Filter pore IDs');self.search.setMaximumWidth(145);self.search.textChanged.connect(self.filter_rows)
        self.kind=combo(['Histogram','Area scatter']);self.kind.currentIndexChanged.connect(self.plot)
        row=self.tabs.widget(2).layout().itemAt(0).widget().layout()
        row.addWidget(self.kind);row.addWidget(self.search)
        self.table.setSortingEnabled(True);self.table.horizontalHeader().setSortIndicator(0,Qt.AscendingOrder);self.table.cellClicked.disconnect();self.table.cellClicked.connect(self.pick)
        self.noiseViews=[View() for _ in range(4)]
        self.noiseText=label('','cyan');self.noiseText.setWordWrap(True)
        panels=[]
        for v,name in zip(self.noiseViews,['01   Clean','02   Noisy','03   Filtered','04   Segmented']):
            if v!=self.noiseViews[0]:v.v.setXLink(self.noiseViews[0].v);v.v.setYLink(self.noiseViews[0].v)
            panels.append(box(label(name,'cyan'),v,vertical=True));panels[-1].layout().setSpacing(1)
        self.noiseText=ui.Readouts(['Input PSNR','Filtered PSNR','Stability F1','Stability IoU','Count error','Area error'])
        self.noisePanels=panels
        self.noiseGrid=QWidget();self.gridImages=QGridLayout(self.noiseGrid)
        self.gridImages.setContentsMargins(0,0,0,0);self.gridImages.setSpacing(4)
        self.noiseColumns=0
        self.noisePage=box(self.noiseGrid,self.noiseText,vertical=True)
        self.noisePage.layout().setSpacing(3)
        self.noisePage.layout().setStretch(0,1)
        self.noiseLinks=box(button('PSNR plot',lambda:self.show_chart('native_psnr')),button('10% limit',self.crossings))
        self.options.layout().addWidget(self.noiseLinks)
        self.stack.addWidget(self.noisePage)
        self.second=combo(B.METHODS);self.second.setCurrentText('Watershed');self.second.currentIndexChanged.connect(self.refresh)
        self.compareMetric=combo(['Section count','Total area','Occupancy','Execution time','Synthetic F1','Native stability F1'])
        self.compareMetric.setMinimumContentsLength(16);self.compareMetric.currentIndexChanged.connect(lambda *_:ui.comparison(self))
        self.compareMetric.setToolTip('Live measurements or archived performance across the five modalities. Unavailable means no matched benchmark.')
        self.compareLayer=combo(['Original','Noisy','Filtered','Segmentation Overlay'])
        self.compareLayer.setMinimumContentsLength(19)
        self.compareLayer.setCurrentIndex(3)
        self.compareLayer.setToolTip('Identical display limits from the original field. Overlay shows measured sections on the processed input. Filtered equals Noisy when filtering is off.')
        self.compareLayer.currentIndexChanged.connect(self.draw_comparison)
        self.compareTools=box(label('Against'),self.second,label('View'),self.compareLayer,label('Chart'),self.compareMetric,None,button('Validation curves',lambda:self.show_chart('unseen_noise')))
        self.main.layout().insertWidget(4,self.compareTools)
        self.compViews=[View(),View()];self.compViews[1].v.setXLink(self.compViews[0].v);self.compViews[1].v.setYLink(self.compViews[0].v)
        self.compText=[label('','cyan') for _ in range(2)]
        self.bars=chart();self.bars.setMinimumHeight(106);self.bars.setMaximumHeight(220)
        self.compareNote=label('','muted');self.compareNote.setWordWrap(True)
        self.inputInfo=label('','muted');self.inputInfo.setWordWrap(True)
        self.inputInfo.setToolTip('Both PSNR values use the original native plane and its calibrated peak. Infinity means pixel-for-pixel agreement.')
        self.comparePage=box(box(*[box(t,v,vertical=True) for t,v in zip(self.compText,self.compViews)]),self.bars,self.compareNote,vertical=True)
        self.comparePage.layout().addWidget(self.inputInfo)
        self.comparePage.layout().setSpacing(3)
        self.stack.addWidget(self.comparePage)
        self.aiText=label('','muted');self.aiText.setWordWrap(True);self.tabs.widget(0).layout().addWidget(self.aiText)
        self.tracks=self.grid();self.trackPlot=chart();self.trackPage=box(label('Archived section associations   /   Cyan linked, amber ambiguous or branching','muted'),self.trackPlot,self.tracks,vertical=True);self.stack.addWidget(self.trackPage)
        self.volTools=box(button('Sections',lambda:self.show_tab(0)),button('Volume',lambda:self.show_tab(1)),button('Section tracks',self.track),button('Measurements',lambda:self.show_tab(2)),None)
        self.main.layout().insertWidget(4,self.volTools)
        self.exportNote=label('','muted');self.exportNote.setWordWrap(True)
        self.outputs=box(card(label('Analysis package','heading'),self.exportNote,button('Choose destination and export',self.export)),card(label('Validation figures','brand'),label('Export the selected comparison or robustness chart.','muted'),button('Choose chart',lambda:self.nav.setCurrentRow(9)),button('Save selected chart',self.save_chart)),None,vertical=True)
        self.stack.addWidget(self.outputs)
        self.rankMode=combo(['Synthetic truth','Native stability']);self.rankRate=combo(['0','1','5','10','20','30','50']);self.rankFilter=combo(['auto','raw'])
        for w in [self.rankMode,self.rankRate,self.rankFilter]:w.currentIndexChanged.connect(self.ranks)
        self.rankChart=chart();self.rankChart.setMaximumHeight(170)
        self.tabs.widget(3).layout().insertWidget(2,self.rankChart)
        self.tabs.widget(3).layout().insertWidget(0,box(self.rankMode,label('Noise %'),self.rankRate,self.rankFilter,button('Rank by F1',self.ranks),button('Save chart',self.save_chart)))
        self.rankCaption=label('','muted');self.rankCaption.setWordWrap(True);self.tabs.widget(3).layout().insertWidget(1,self.rankCaption)
        self.source.setMinimumContentsLength(18)
        self.meta.setWordWrap(True);self.legend.setWordWrap(True)
        self.exportBtn.setEnabled(False);self.valid=False;self.previewRaw=None;self.paired=None
        self.endTimer=QTimer(self);self.endTimer.setSingleShot(True);self.endTimer.timeout.connect(self.preview)
        self.tabs.widget(1).layout().itemAt(0).widget().layout().addWidget(button('Opacity',self.volume_alpha))
    def sync_rate(self,n):
        with QSignalBlocker(self.rates):self.rates.setCurrentIndex(self.rates.findText(str(n)+'%'))
    def polish_tools(self):
        self.metrics=ui.Readouts(['Measured sections','Total area (µm²)','Density (/mm²)','Occupancy'])
        self.pickInfo=label('','muted');self.pickInfo.setWordWrap(True)
        self.main.layout().insertWidget(self.main.layout().indexOf(self.stack),self.metrics)
        tab=self.tabs.widget(0).layout()
        self.captions=[label('Original image','cyan'),label('Segmentation result','cyan')]
        tab.insertWidget(1,box(*self.captions));tab.insertWidget(3,self.pickInfo)
        tab.setSpacing(3);tab.setStretchFactor(self.pair,1)
        tab.itemAt(1).widget().setFixedHeight(23)
        self.pair.setChildrenCollapsible(False)
        self.layer.setToolTip('Measured excludes unresolved candidates. Quality separates measured, unresolved and frame-connected regions.')
        self.reference.setToolTip('Choose the reference for the left panel. Both image views share zoom and pan.')
        self.rail.setFixedWidth(214)
        self.focusBtn=button('Expand   F10',self.toggle_focus)
        self.focusBtn.setFixedWidth(115)
        self.focusBtn.setToolTip('Maximize the current workspace. Press Esc to return.')
        self.main.layout().itemAt(0).widget().layout().addWidget(self.focusBtn)
        self.main.layout().setSpacing(4)
        self.canvas.setMinimumHeight(136)
        self.msplit=self.tabs.widget(2).findChild(QSplitter)
        self.msplit.setHandleWidth(8);self.msplit.setChildrenCollapsible(False)
        self.msplit.setSizes([650,300]);self.msplit.setStretchFactor(0,1);self.msplit.setStretchFactor(1,1)
        self.msplit.setToolTip('Drag the divider to resize the table and plot.')
        self.detail=label('Select a row to inspect a measured section.','muted');self.detail.setWordWrap(True)
        self.locate=button('Locate section',self.locate_section);self.locate.setFixedWidth(145)
        self.tabs.widget(2).layout().insertWidget(1,box(self.detail,self.locate))
        self.table.setHorizontalScrollMode(QAbstractItemView.ScrollPerPixel)
        self.table.verticalHeader().setDefaultSectionSize(26)
        self.table.cellDoubleClicked.connect(lambda *_:self.locate_section())
        self.bars.setMinimumHeight(112)
        self.comparePage.layout().setStretch(0,3);self.comparePage.layout().setStretch(1,1)
        self.volTools.layout().addWidget(button('Reset camera',lambda:ui.reset_camera(self) if self.gl and self.valid and self.tabs.currentIndex()==1 else self.fit()))
        self.voltype.setItemText(6,'Material surface')
        self.voltype.addItem('Enclosed candidates')
        self.voltype.setItemText(7,'Bracketed paths (uncertain)')
        self.voltype.setToolTip('Global IDs are voxel components. Tracks link separate 2D observations and can branch or terminate.')
        self.voltype.setMinimumContentsLength(22)
        self.voltype.currentIndexChanged.connect(self.volume_changed)
        self.clip.sliderReleased.connect(self.volume_changed)
        self.vnote=label('','muted');self.vnote.setWordWrap(True);self.tabs.widget(1).layout().addWidget(self.vnote)
        self.tabs.widget(1).layout().setStretchFactor(self.holder,1)
        self.vnote.setMaximumHeight(40)
        self.tabs.currentChanged.connect(self.volume_caption)
        self.bar.setTextVisible(True);self.bar.setAlignment(Qt.AlignCenter)
        self.bar.setStyleSheet('QProgressBar{border:1px solid #264561;background:#12273d;border-radius:4px;color:white} QProgressBar::chunk{background:#087871}')
        self.bar.setFixedHeight(19)
        self.resize(1420,810)
        self.nav.setToolTip('F11 starts the guided demonstration. Alt + Left or Right changes stages.')
        self.showFields=[self.left,self.right,self.previewView,self.xz,self.yz,*self.noiseViews,*self.compViews]
        for v in self.showFields:
            v.ci.layout.setContentsMargins(2,2,2,2)
            v.setMinimumHeight(78)
        self.setStyleSheet(self.styleSheet()+"""
        QSplitter::handle:vertical{background:#375268;border-radius:3px}
        QSplitter::handle:hover{background:#49c7bb}
        QProgressBar{font-size:12px}
        QPushButton:pressed{background:#11665f}
        QHeaderView::section{color:#d5e6f4;padding:5px}
        QTableView::item:selected{background:#166358;color:#ffffff}
        """)
    def volume_changed(self,*_):
        if self.gl and self.valid and self.tabs.currentIndex()==1:
            self.gl.clear();self.status.setText('View changed. Select Render to apply it.')
        self.volume_caption()
    def volume_caption(self,*_):
        if not self.data or not self.data['meta'].get('volume'):return
        isfull=self.data['meta'].get('full')
        self.voltype.setItemText(0,'Connected voxel IDs' if isfull else 'ROI candidate volumes')
        self.voltype.model().item(9).setEnabled(bool(isfull))
        if not isfull and self.voltype.currentIndex()==9:self.voltype.setCurrentIndex(0)
        self.vnote.setText('X coral   /   Y green   /   Z blue     ·     '+('Enclosed candidate IDs only. Sampled preview may omit small components.' if self.voltype.currentIndex()==9 else 'Global voxel components, including truncated and unresolved regions. Display sampled in XY.' if isfull else 'Local volumetric segmentation. Frame contact is not proof of exterior background.'))
    def render3d(self):
        if self.voltype.currentText()=='Enclosed candidates':
            if not self.data or not self.data['meta'].get('full'):
                self.status.setText('Select Full stack and run analysis to inspect enclosed candidates.');return
            # Use only the archived measured IDs in this display layer.
            with QSignalBlocker(self.voltype):
                original=self.data
                try:
                    self.data=dict(original,instances=original['measured'])
                    self.voltype.setCurrentIndex(0)
                    Window.render3d(self)
                    if self.gl and self.gl.items:
                        # The legacy volume renderer stores percentages directly in
                        # an 8-bit alpha channel. Map only this sparse preview to RGBA.
                        item=self.gl.items[0]
                        rgba=item.data.copy()
                        visible=rgba[...,3]>0
                        rgba[visible,:3]=np.maximum(rgba[visible,:3],130)
                        rgba[visible,3]=round(255*self.opacity.value()/100)
                        item.setData(rgba)
                finally:
                    self.voltype.setCurrentIndex(9)
                    self.data=original
        else:super().render3d()
        if self.gl and self.gl.items and not self.error:
            if not hasattr(self,'triad'):self.triad=ui.Triad(self.gl)
            self.volume_caption();ui.light(self);QTimer.singleShot(100,lambda:ui.reset_camera(self) if self.valid and self.tabs.currentIndex()==1 else None)
    def resizeEvent(self,event):
        super().resizeEvent(event)
        if getattr(self,'built',False) and self.nav.currentRow()==6:QTimer.singleShot(30,self.arrange_noise)
    def arrange_noise(self):
        cols=4 if self.noiseGrid.width()>2.2*self.noiseGrid.height() else 2
        if cols==self.noiseColumns:return
        self.noiseColumns=cols
        for i,p in enumerate(self.noisePanels):
            self.gridImages.removeWidget(p);self.gridImages.addWidget(p,i//cols,i%cols)
        QTimer.singleShot(60,self.frame_images)
    def frame_images(self):
        if not self.built:return
        if self.noisePage.isVisible():self.arrange_noise()
        for v in self.showFields:
            if not v.isVisible() or v.img.image is None:continue
            if v in [self.previewView,self.left,self.compViews[0],self.noiseViews[0],self.xz,self.yz]:
                v.v.setRange(rect=v.img.boundingRect(),padding=.012)
            if v.bar is not None:
                v.bar.text.setColor('#ffffff');v.bar.text.fill=pg.mkBrush(5,15,28,220)
                v.bar.text.setFont(QFont(QApplication.font().family(),10,QFont.DemiBold))
    def fit(self):
        super().fit();self.frame_images()
    def panel_titles(self):
        left={'Native':'Original image','Processed':'Preprocessed image','Clean measured':'Clean measured sections'}
        right={'Instances':'Segmentation result  ·  Individual candidates','Measured':'Measured sections','Contours':'Closed contours','Ellipses':'Fitted ellipses','Processed':'Preprocessed image','Quality':'Measurement eligibility','Probability':'Model score  ·  Uncalibrated'}
        self.captions[0].setText(left.get(self.reference.currentText(),self.reference.currentText()))
        self.captions[1].setText(right.get(self.layer.currentText(),self.layer.currentText()))
    def details(self):
        self.locate.setEnabled(False);self.detail.setText('Select a row to inspect a section. Drag the divider to resize the table.')
        if not self.data:return
        t=self.data['table']
        if 'id' not in t:return
        q=t[t.id==self.selected]
        if q.empty:return
        r=q.iloc[0];self.locate.setEnabled(True)
        if 'area' in t:
            self.detail.setText(f"<b>Section {int(r.id)}</b>   ·   Area {r.area:,.2f} µm²   ·   Perimeter {r.perimeter:,.2f} µm   ·   Ellipse area {r.ellipse:,.2f} µm²<br>Semi-axes {r.a:.2f} × {r.b:.2f} µm   ·   Orientation {r.angle_deg:.2f}°   ·   Circularity {r.circularity:.3f}   ·   Eccentricity {r.eccentricity:.3f}")
        else:self.detail.setText(f'Volume ID {self.selected}')
    def locate_section(self):
        if self.data['meta']['volume']:self.show_tab(0)
        else:self.nav.setCurrentRow(3)
        self.layer.setCurrentText('Instances');self.repaint_data()
    def escape(self):
        if self.focusMode:self.toggle_focus()
        else:self.present.setChecked(False)
    def toggle_focus(self):
        if not self.focusMode and (not self.focusBtn.isVisible() or not self.focusBtn.isEnabled()):return
        self.focusMode=not self.focusMode
        if self.focusMode:
            self.savedWindow=self.windowState()
            self.folded=[]
            for j in range(self.main.layout().count()):
                w=self.main.layout().itemAt(j).widget()
                if w and w!=self.stack and not w.isHidden():self.folded.append(w)
            self.folded.extend(w for w in [self.rail,self.hist,self.toolbar,self.pickInfo,self.pixel,self.noiseText,self.bars,self.compareNote,self.aiText] if w.isVisible())
            for w in self.folded:w.hide()
            self.showFullScreen()
            QToolTip.showText(self.mapToGlobal(QPoint(20,25)),'Esc or F10 to return',self)
        else:
            for w in self.folded:w.show()
            self.setWindowState(self.savedWindow);self.layout_page()
        QTimer.singleShot(120,self.frame_images)


    def volume_alpha(self):
        v,ok=QInputDialog.getInt(self,'Volume opacity','Opacity (%)',self.opacity.value(),1,100)
        if ok:self.opacity.setValue(v);self.render3d()
    def track(self):
        k=self.key.currentText();p=D.parent/'submission'/k
        if not (p/'edges.csv').exists():self.status.setText('Choose an AF555 stack for tracks.');return
        t=pd.read_csv(p/'edges.csv');n=pd.read_csv(p/'nodes.csv');self.fill(self.tracks,t[t.z.between(self.z.value()-2,self.z.value()+2)])
        a=self.trackPlot;a.clear();a.setLabel('bottom','Z index');a.setLabel('left','Section area','µm²')
        top=n.track.value_counts().head(15).index
        for _,q in n[n.track.isin(top)].groupby('track'):a.plot(q.z.to_numpy(),q.area.to_numpy(),pen='#4ddac8')
        r=n.merge(t[(~t.linked)|t.split|t['merge']],left_on=['z','id'],right_on=['z','src'])
        a.plot(r.z.to_numpy(),r.area.to_numpy(),pen=None,symbol='o',symbolSize=4,symbolBrush='#ffc478')
        a.setTitle('15 longest section tracks and flagged associations   /   table within two slices')
        self.stack.setCurrentWidget(self.trackPage)
    def show_chart(self,name):
        self.chart.setCurrentText('Definitive / '+name);self.openchart()
    def save_chart(self):
        p=self.charts.get(self.chart.currentText())
        if not p:return
        f,_=QFileDialog.getSaveFileName(self,'Save validation figure',p.name,'PNG (*.png)')
        if f:
            try:shutil.copyfile(p,f);self.status.setText('Saved '+f)
            except OSError as e:self.status.setText(str(e))
    def crossings(self):
        self.nav.setCurrentRow(9);self.source.setCurrentText('definitive / native_crossings')
    def audit(self):
        if self.built and self.source.currentIndex()>=0:self.rankChart.hide();self.rankCaption.setText('Source table   /   '+self.source.currentText())
        super().audit()
    def ranks(self,*_):
        g='native' if self.rankMode.currentIndex() else 'unseen'
        q=pd.read_csv(F/(g+'_scores.csv'));q=q[(q.key=='ALL')&(q.rate==int(self.rankRate.currentText()))&(q['mode']==self.rankFilter.currentText())]
        q=q[q.n==q.n.max()].sort_values('f1',ascending=False)
        self.rankChart.clear();self.rankChart.setYRange(0,100,padding=.02)
        self.rankChart.setLabel('left','Object F1 (%)');self.rankChart.addItem(pg.BarGraphItem(x=np.arange(len(q)),height=q.f1.to_numpy()*100,width=.6,brushes=['#57e5ca' if k=='Modular' else '#4888b7' for k in q.method]))
        self.rankChart.getAxis('bottom').setTicks([list(enumerate(q.method))])
        self.rankChart.show()
        self.rankCaption.setText('Native clean-reference stability    /    Agreement with each method’s own clean result. No independent biological labels.' if g=='native' else 'Synthetic ground truth    /    Object matching at IoU ≥ 0.50. Teal marks Modular, the production method.')
        self.source.setCurrentIndex(-1);self.source.setPlaceholderText('All modalities | ranked')
        self.fill(self.validation,q[['method','precision','recall','f1','iou','dice','mean_boundary_f1','tp','fp','fn','splits','merges','mean_err_count','mean_err_mean_area','mean_err_mean_a','mean_err_mean_b']])
        self.chart.setCurrentText('Definitive / '+g+'_noise')
    def fill(self,w,d):
        if w is not self.table:
            super().fill(w,d)
            if w is self.validation and 'method' in d and 'mean_boundary_f1' in d:ui.format_table(w,d,True)
            else:w.setHorizontalHeaderLabels([ui.title(k) for k in d.columns]);w.resizeColumnsToContents()
            return
        w.setSortingEnabled(False);super().fill(w,d);ui.format_table(w,d)
        for i in range(w.rowCount()):
            for j in range(w.columnCount()):w.setItem(i,j,Item(w.item(i,j).text()))
        w.setSortingEnabled(True)
        if self.built:
            self.filter_rows()
    def filter_rows(self,*_):
        if not self.data or 'id' not in self.data['table']:return
        j=self.data['table'].columns.get_loc('id')
        for i in range(self.table.rowCount()):self.table.setRowHidden(i,self.search.text() not in self.table.item(i,j).text())
    def pick(self,row,col):
        d=self.data['table']
        if 'id' not in d:return
        num=int(float(self.table.item(row,d.columns.get_loc('id')).text()))
        super().pick(int(np.flatnonzero(d.id==num)[0]),col)
        self.details()
        self.layer.setCurrentText('Instances')
        self.show_tab(2)
    def inspect(self,x,y):
        super().inspect(x,y);self.details();self.pixel.show()
        d=self.data['table']
        if 'id' not in d:return
        for i in range(self.table.rowCount()):
            if int(float(self.table.item(i,d.columns.get_loc('id')).text()))==self.selected:self.table.selectRow(i);break
        q=d[d.id==self.selected]
        if len(q) and 'area' in q:self.pixel.setText(self.pixel.text()+f'  /  Area {q.iloc[0].area:.1f} µm²   Perimeter {q.iloc[0].perimeter:.1f} µm')
    def plot(self,*_):
        if not self.data:return
        k=self.column.currentText();d=self.data['table']
        if not k:return
        if self.kind.currentIndex() and 'area' in d and k in d:
            self.figure.clear();ax=self.figure.subplots();ax.set_facecolor('#101e30');ax.scatter(d.area,d[k],color='#4edbc6',s=14);ax.set_xlabel('Area (µm²)',color='white');ax.set_ylabel(k,color='white');ax.tick_params(colors='white');self.canvas.draw_idle()
        else:super().plot()
    def reset_view(self):
        for s in [self.bright,self.gain,self.vgain,self.vbright]:s.setValue(100)
        self.opacity.setValue(65);self.previewView.v.autoRange();self.fit();self.repaint_data()
    def preview(self):
        if self.nav.currentRow()!=1:return
        if self.job and self.job.isRunning():self.previewTimer.start(180);return
        k,z=self.key.currentText(),self.z.value()
        def ready(a):
            if (k,z)==(self.key.currentText(),self.z.value()) and self.nav.currentRow()==1:
                self.previewRaw=a;self.draw_preview();self.previewView.v.autoRange();self.status.setText('Native CZI   /   Display controls do not change the analysis input.');self.bar.setValue(100)
        self.submit(lambda cancel:B.read(k,z),ready)
    def draw_preview(self,*_):
        if self.previewRaw is None:return
        a=display(self.previewRaw,self.vgain.value()/100)
        self.previewView.show_data(np.clip(a.astype('i')+self.vbright.value()-100,0,255).astype('B'),self.catalog[self.key.currentText()]['dx'])

    def end(self):
        super().end()
        if self.nav.currentRow()==1 and self.previewRaw is None and not self.stopped and not self.error:self.previewTimer.start(100)
    def refresh(self,*_):
        super().refresh()
        if not self.built:return
        self.valid=False;self.paired=None
        if self.source.findText('Current run')>=0:
            with QSignalBlocker(self.source):self.source.removeItem(self.source.findText('Current run'))
            self.validation.clearContents()
        self.exportBtn.setEnabled(False);self.stats.clear();self.legend.clear()
        if self.nav.currentRow()==1:
            self.previewRaw=None;self.previewView.img.clear();self.previewTimer.start(180)
        self.layout_page()
    def page(self,i):
        if i<0:return
        if self.focusMode:self.toggle_focus()
        if not self.job or not self.job.isRunning():self.status.setText('Ready' if not self.valid else 'Current result available')
        self.title.setText(pages[i]);self.tip.setText(tips[i])
        if i==8:
            if self.catalog[self.key.currentText()]['Z']==1:self.key.setCurrentText('C2_AF555')
            self.volume.setChecked(True)
        elif i in (1,2,3,4,6,7):
            if self.volume.isChecked():self.volume.setChecked(False);self.method.setCurrentText('Modular')
        if i==7 and self.method.currentText() not in B.RESEARCH:self.method.setCurrentText('Patch CNN')
        if i==1:self.previewTimer.start(100)
        if i==9:self.ranks()
        if i in (2,3,7):self.reference.setCurrentIndex(0)
        if i in (2,3,7):self.layer.setCurrentText({2:'Processed',3:'Instances',7:'Probability'}[i])
        self.layout_page()
    def show_tab(self,i):
        if i!=3 and not self.valid:self.stack.setCurrentWidget(self.empty);return
        self.stack.setCurrentWidget(self.tabs);self.tabs.setCurrentIndex(i)
        if i==0 and self.data is not None and self.data['meta']['volume']:QTimer.singleShot(80,self.fit)
    def layout_page(self):
        i=self.nav.currentRow();active=i not in (0,9,10)
        self.head.setVisible(active);self.meta.setVisible(active)
        self.options.setVisible(active and i!=1 and not self.full.isChecked());self.guide.setVisible(i in (4,6) or (active and self.noise.value()>0 and i!=1))
        self.sweepBtn.setVisible(i==6)
        self.volume.setVisible(i==8);self.full.setVisible(i==8);self.volTools.setVisible(i==8)
        self.compareTools.setVisible(i==4);self.aiText.setVisible(i==7);self.hist.setVisible(i==2)
        self.stats.setVisible(active and self.valid and i==8);self.legend.setVisible(active and self.valid and i in (2,8))
        self.metrics.setVisible(self.valid and i==3)
        self.noiseLinks.setVisible(i==6)
        self.z.setEnabled(self.z.maximum()>0)
        for b in self.head.findChildren(QPushButton):
            if b.text() in ('Back','Next'):b.setEnabled(self.z.isEnabled() and (self.z.value()>0 if b.text()=='Back' else self.z.value()<self.z.maximum()))
        self.focusBtn.setVisible(i in (1,2,3,4,6,7,8))
        self.focusBtn.setEnabled(i==1 or self.valid)
        self.pickInfo.setVisible(i==3 and self.valid)
        if i==5 and self.valid:self.details()
        if i in (1,2,3,4,6,7,8):QTimer.singleShot(60,self.frame_images)
        self.meta.setVisible(active and i not in (3,4,5,6))
        if i==5:self.options.hide();self.stats.hide();self.legend.hide()
        self.pixel.setVisible(i==8 or (i==3 and self.selected>0))
        self.exportBtn.setEnabled(self.valid and i!=1 and (i!=4 or bool(self.paired)))
        self.runBtn.setText('Compare' if i==4 else 'Load image' if i==1 else 'Run analysis')
        if i==0:self.stack.setCurrentWidget(self.home)
        elif i==1:self.stack.setCurrentWidget(self.viewPage)
        elif i==9:self.show_tab(3)
        elif i==10:
            self.exportNote.setText(self.recent.text()+'   /   CSV, NPZ, PNG and supported volume assets' if self.valid else 'Run detection or volume analysis first. No current result.')
            self.stack.setCurrentWidget(self.outputs)
        elif not self.valid or (i==4 and not self.paired):self.stack.setCurrentWidget(self.empty)
        elif i==4:self.stack.setCurrentWidget(self.comparePage)
        elif i==6 and not self.data['meta']['volume']:self.stack.setCurrentWidget(self.noisePage)
        else:self.show_tab(2 if i==5 else 0)
    def draw_comparison(self,*_):
        if not self.paired:return
        first=self.paired[0];meta=first['meta'];summary=first['summary']
        idx=self.compareLayer.currentIndex()
        key=('raw','noisy','processed','processed')[idx]
        # A shared native intensity window avoids independently stretching away noise.
        lo,hi=np.percentile(first['raw'][::4,::4],[.3,99.7])
        for view,result in zip(self.compViews,self.paired):
            gray=np.clip((result[key].astype('f')-lo)*255/max(1,hi-lo),0,255).astype('B')
            img=overlay(cv2.cvtColor(gray,cv2.COLOR_GRAY2RGB),result['measured'],.65) if idx==3 else gray
            view.show_data(img,meta['dx'])
        enabled=meta['filtering']!='none'
        state='ON ('+meta['filtering']+')' if enabled else 'OFF'
        stage=self.compareLayer.currentText()
        if idx==3:stage='Overlay on '+('filtered' if enabled else 'unfiltered')+' input'
        if idx==2 and not enabled:stage='Noisy input unchanged'
        self.inputInfo.setText(f"{stage}   ·   {meta['noise']}% noise   ·   Seed {meta['seed']}   ·   Filter {state}   ·   Input PSNR {ui.db_text(summary['input_psnr'])}   ·   Post-filter PSNR {ui.db_text(summary['filtered_psnr'])}")
    def start(self,sweep=False):
        if self.job and self.job.isRunning():return
        i=self.nav.currentRow()
        if i==1:self.preview();return
        if i==8 and not self.volume.isChecked():self.status.setText('Select AF555 and enable 3D.');return
        self.started=self.epoch
        if i!=4:
            if sweep:self.noise.setValue(50)
            self.paired=None
            return super().start(sweep)
        args=dict(key=self.key.currentText(),z=self.z.value(),volume=False,filtering=self.filtering.currentText(),noise=self.noise.value(),seed=self.seed.value(),size=self.size.value()|1)
        names=[self.method.currentText(),self.second.currentText()]
        if names[0]==names[1]:self.status.setText('Choose two different methods.');return
        def compute(cancel):
            pair=[B.run(**args,method=n,cancel=cancel,progress=lambda j:self.progress.emit((p*100+j)//2)) for p,n in enumerate(names)]
            for key in ('raw','noisy','processed'):
                if not np.array_equal(pair[0][key],pair[1][key]):
                    raise ValueError(f'Cannot compare methods. The {key} image differs between runs.')
            return pair
        def done(pair):
            if self.started!=self.epoch:return
            a,b=pair
            self.paired=pair;self.receive((a,a['meta'],a['summary']['runtime_s'],pd.DataFrame([dict(x['summary'],method=x['meta']['method']) for x in pair])))
        self.submit(compute,done)
    def receive(self,bundle):
        if self.started!=self.epoch:self.status.setText('Settings changed. Run again.');return
        super().receive(bundle)
        if self.error:return
        self.valid=True
        i=self.nav.currentRow()
        if i==2:self.layer.setCurrentText('Processed')
        if i==7:self.layer.setCurrentText('Probability' if self.data.get('probability') is not None else 'Instances')
        if i==9:self.ranks()
        d=self.data;s=d['summary'];m=d['meta']
        self.recent.setText(f"Latest run   /   {m['key']}   Z {m['z']}   /   {m.get('method','Full stack')}   /   {len(d['table']):,} measurements")
        if not m['volume']:
            self.legend.setText(f"{s['count']} measured    /    {s['area_um2']:,.1f} µm²    /    {s['density_mm2']:.2f} per mm²    /    {s['occupancy']:.2%} occupancy    /    PSNR {s['input_psnr']:.2f} to {s['filtered_psnr']:.2f} dB")
            self.metrics.values([f"{s['count']:,}",f"{s['area_um2']:,.1f}",f"{s['density_mm2']:,.2f}",f"{s['occupancy']:.2%}"])
            unresolved=np.unique(d['instances'][d['state']==2]);unresolved=int((unresolved>0).sum())
            frame=cv2.connectedComponents((d['state']==3).astype('B'),connectivity=4)[0]-1
            self.pickInfo.setText(f'<span style="color:#5ce0cf">Measured {s["count"]}</span>   ·   <span style="color:#ffc071">Unresolved {unresolved}</span>   ·   <span style="color:#bfacff">Frame-connected {frame}</span>    /    Choose Quality to inspect these classes.')
            self.hist.clear();self.hist.setLabel('bottom','Native counts   /   Cyan original, amber processed');self.hist.setLabel('left','Pixels')
            for field,color in [('raw','#48dacf'),('processed','#ffbf68')]:
                y,x=np.histogram(d[field],128,range=(0,m['peak']));self.hist.plot(x[:-1],y,pen=color)
            for view,field in zip(self.noiseViews,['raw','noisy','processed','processed']):
                a=display(d[field],1)
                if view==self.noiseViews[-1]:a=overlay(cv2.cvtColor(a,cv2.COLOR_GRAY2RGB),d['measured'],.65)
                view.show_data(a,m['dx'])
            self.noiseViews[0].v.autoRange()
            errs=[s.get('stability_err_count'),s.get('error_area_um2')]
            self.noiseText.values([ui.db_text(s['input_psnr']),ui.db_text(s['filtered_psnr']),metric(s.get('stability_f1')),metric(s.get('stability_iou')),*[metric(e) for e in errs]],[4+j for j,e in enumerate(errs) if pd.notna(e) and e>.10])
            self.noisePanels[2].layout().itemAt(0).widget().setText('03   Filtered' if m['filtering']!='none' else '03   Filter off')
            self.aiText.setText('RF uses sparse labels. Patch CNN training used 60 synthetic fields and 1,800 updates. Scores are uncalibrated. Open Validation to compare object F1.')
            if self.paired:
                for j,u in enumerate(self.paired):
                    q=u['summary'];name=u['meta']['method']
                    self.compText[j].setText(f"{name}   /   {q['count']} sections   /   {q['area_um2']:,.0f} µm²   /   {q['occupancy']:.2%}   /   {q['runtime_s']:.2f} s")
                self.draw_comparison()
                ui.comparison(self)
        self.layout_page()
        if self.nav.currentRow()==7 and d.get('probability') is not None:
            self.reference.setCurrentText('Clean measured')
        if m['volume']:QTimer.singleShot(100,self.fit)
        self.status.setText('Results ready   /   Export for full precision')
    def repaint_data(self,*args):
        if not self.built or not self.data:return
        self.panel_titles()
        d=self.data;k=self.layer.currentText()
        if k in ('Binary mask','Pore IDs'):
            raw=self.plane(d['raw']);ids=self.plane(d['measured']);base=display(raw,self.gain.value()/100);dx=d['meta']['dx']
            self.left.show_data(base,dx);a=(ids>0).astype('B')*255
            if k=='Pore IDs':
                a=overlay(cv2.cvtColor(base,cv2.COLOR_GRAY2RGB),ids,self.opacity.value()/100)
                if 'x_px' in d['table']:
                    for r in d['table'].itertuples():
                        pt=(int(r.x_px),int(r.y_px))
                        for ink,width in [((2,12,24),6),((245,255,255),2)]:cv2.putText(a,str(r.id),pt,cv2.FONT_HERSHEY_SIMPLEX,1.05,ink,width,cv2.LINE_AA)
                else:self.status.setText('Pore IDs require measured planar sections.')
            self.right.show_data(a,dx)
        else:super().repaint_data(*args)
        if d['meta']['volume']:
            # ViewBox expects horizontal scale divided by vertical scale.
            m=d['meta']
            for view,step in [(self.xz,m['dx']),(self.yz,m['dy'])]:
                view.v.setAspectLocked(True,step/m['dz'])
        if self.bright.value()!=100:
            for v in [self.left,self.right]:
                if v.img.image is not None:v.img.setImage(np.clip(v.img.image.astype('i')+self.bright.value()-100,0,255).astype('B'),autoLevels=False,levels=(0,255))
    def export(self):
        if not self.valid:self.status.setText('Run an analysis before exporting.');return
        if self.data['meta'].get('full'):return super().export()
        folder=QFileDialog.getExistingDirectory(self,'Export analysis package')
        if not folder:return
        pair=self.paired or [self.data];rows=self.summary.copy()
        def save(cancel):
            dest=[]
            for d in pair:
                if cancel():raise InterruptedError
                p=B.export(d,folder);dest.append(str(p));rows.to_csv(p/'experiment.csv',index=False)
                if d['raw'].ndim==2:
                    base=cv2.cvtColor(display(d['raw'],1),cv2.COLOR_GRAY2RGB)
                    for key in ['raw','processed','noisy']:cv2.imwrite(str(p/(key+'.png')),d[key])
                    ids=d['measured'];cv2.imwrite(str(p/'mask.png'),(ids>0).astype('B')*255)
                    cv2.imwrite(str(p/'instances.png'),overlay(base,ids,.65)[:,:,::-1])
                    a=base.copy();a[contour_pixels(ids)]=(50,250,195);cv2.imwrite(str(p/'contours.png'),a[:,:,::-1])
                    a=base.copy()
                    for r in d['table'].itertuples():cv2.ellipse(a,(round(r.x_px),round(r.y_px)),(round(r.a/d['meta']['dx']),round(r.b/d['meta']['dy'])),r.angle_deg if np.isfinite(r.angle_deg) else 0,0,360,(255,195,74),2)
                    cv2.imwrite(str(p/'ellipses.png'),a[:,:,::-1])
            return dest
        def saved(paths):
            self.status.setText('Saved  '+'   '.join(paths));self.status.setToolTip('\n'.join(paths))
            self.exportNote.setText('Saved to '+' and '.join(paths))
        self.submit(save,saved)
def launch():
    app=QApplication(sys.argv);fonts(app);w=Front();w.showMaximized();sys.exit(app.exec())
if __name__=='__main__':launch()


