"""Final workstation, extending the original research window."""
from studio.app import *
from studio.stack_view import load_full,export_full,D
import json
class Studio(Window):
    def __init__(self):
        super().__init__()
        self.mode.setItemText(0,'Guided analysis')
        self.volume.setText('3D')
        self.full=QCheckBox('Full stack')
        self.voltype.addItems(['Material surface','Bracketed paths','Possible exterior'])
        self.voltype.setMinimumContentsLength(19)
        self.layer.setMinimumContentsLength(14)
        self.full.setToolTip('Open the clean full acquisition reconstruction. Quantitation uses native voxels.')
        layout=self.centralWidget().layout().itemAt(1).widget().layout()
        head=layout.itemAt(0).widget()
        head.layout().insertWidget(3,self.full)
        self.legend=label('','muted');self.legend.setWordWrap(True)
        layout.insertWidget(4,self.legend)
        layout.setStretchFactor(self.tabs,1)
        self.guide=box(label('Impulse noise'),self.noise,self.nInfo,label('Seed'),self.seed)
        layout.insertWidget(3,self.guide)
        self.options.layout().itemAt(6).widget().hide()
        self.options.layout().itemAt(7).widget().hide()
        self.options.layout().addStretch()
        self.layer.addItems(['Partial paths','Spanning paths','Unresolved','Singleton flags'])
        self.style2=STYLE+"""
        QTabBar::tab {padding:8px 14px; margin-right:3px;}
        QTabBar::tab:selected {border-bottom:2px solid #24B5A5;}
        QTableView {alternate-background-color:#142338;selection-background-color:#17504F;}
        QCheckBox {padding:4px;}
        QTextBrowser {border:none;background:#142338;padding:18px;}
        QListWidget::item {padding:9px 5px;}
        QProgressBar {max-height:12px;border:0;background:#233348;}
        """
        self.setStyleSheet(self.style2);self.bar.setTextVisible(False)
        for t in (self.table,self.validation):t.setAlternatingRowColors(True)
        self.meta.setWordWrap(True)
        self.full.toggled.connect(self.toggle_full)
        self.volume.toggled.connect(self.refresh)
        self.mode.currentIndexChanged.connect(self.refresh)
        for w in [self.key,self.method,self.filtering]:w.currentIndexChanged.connect(self.refresh)
        for w in [self.noise,self.seed,self.size,self.z]:w.valueChanged.connect(self.refresh)
        self.files.update({'Release / '+p.stem:p for p in D.glob('*.csv')})
        self.charts.update({'Release / '+p.stem:p for p in D.glob('*.png')})
        self.charts.update({'Definitive / '+p.stem:p for p in (D.parent/'definitive').glob('*.png')})
        self.method.setToolTip('Modular + blind is the frozen default. Random Forest, RF hybrid and patch CNN methods are experimental. Scores are not biological probabilities.')
        self.chart.clear();self.chart.addItems(list(self.charts))
        self.source.clear();self.source.addItems(list(self.files))
        self.mode.setCurrentIndex(0)
        self.refresh()
        self.setWindowTitle('Hydrogel Analysis Studio   /   Research workstation')
    def dashboard(self):
        super().dashboard()
        self.info.append('<h2>Full acquisition processing</h2>')
        for k,m in self.catalog.items():
            n=len(list((D/k).glob('section*.npz')))
            state='Volume available' if (D/k/'stack.json').exists() else ('Planar only' if m['Z']==1 else 'Volume pending')
            self.info.append(f'<p>{k} &nbsp; {n} / {m["Z"]} sections &nbsp; · &nbsp; {state}</p>')
        self.info.append('<p>All outputs provisional. Full stack opens global face-connected labels. A component ID does not imply a pore. Modular is recommended for sections. Local and Map evidence are experimental.</p>')
    def fill(self,w,d):
        super().fill(w,d.astype(object).where(d.notna(),'N/A'))
    def toggle_full(self,on):
        if on:self.volume.setChecked(True);self.noise.setValue(0);self.filtering.setCurrentIndex(0)
        self.refresh()
    def refresh(self,*_):
        k=self.key.currentText();m=self.catalog[k];v=self.volume.isChecked()
        if not v:self.full.setChecked(False)
        self.full.setEnabled(m['Z']>1)
        full=self.full.isChecked()
        self.tabs.setTabEnabled(1,v)
        self.guide.setVisible(not full);self.options.setVisible(not full and bool(self.mode.currentIndex()));self.options.setEnabled(not full)
        self.seed.setVisible(bool(self.mode.currentIndex()))
        self.guide.layout().itemAt(3).widget().setVisible(self.seed.isVisibleTo(self.guide))
        z=f"   ·   Z step {m['dz']:.3f} µm" if m['Z']>1 else ''
        n=self.z.value()
        dims=f"{m['X']} × {m['Y']}"
        if full:dims+=f" × {m['Z']}  full stack"
        elif v:dims=f"384 × 384 × {min(n+12,m['Z']-1)-max(0,n-12)+1}  central ROI"
        self.meta.setText(f"{dims}    ·    XY {m['dx']:.4f} µm{z}    ·    {m['bits']} bit    ·    {self.method.currentText() if not full else 'Global connectivity'}")
        if self.data is not None:
            self.stats.setText('Settings changed · run to refresh before inspection or export')
            self.exportBtn.setEnabled(False);self.tabs.setTabEnabled(0,False);self.tabs.setTabEnabled(1,False);self.tabs.setTabEnabled(2,False)
            self.tabs.setCurrentIndex(4);self.legend.clear()
        self.epoch=getattr(self,'epoch',0)+1
    def start(self,sweep=False):
        self.started=self.epoch
        if not self.full.isChecked():return super().start(sweep)
        k=self.key.currentText();z=self.z.value()
        def load(cancel):
            t=time.perf_counter();d=load_full(k,z,cancel,self.progress.emit)
            return d,d['meta'],time.perf_counter()-t,pd.DataFrame([d['summary']])
        self.submit(load,self.receive)
    def receive(self,bundle):
        if self.started!=self.epoch:
            self.status.setText('Settings changed during processing · run again');return
        d,c,t,rows=bundle
        if self.data and self.data['raw'].shape!=d['raw'].shape:self.data=None
        for i in [0,1,2]:self.tabs.setTabEnabled(i,i!=1 or c['volume'])
        self.exportBtn.setEnabled(True)
        self.layer.blockSignals(True);self.reference.blockSignals(True)
        self.reference.setCurrentIndex(0);self.layer.setCurrentIndex(0)
        self.layer.blockSignals(False);self.reference.blockSignals(False)
        super().receive(bundle)
        if self.error:return
        s=d['summary']
        if c.get('full'):
            self.stats.setText(f"{c['key']}   ·   {s['components']:,} connected IDs    ·    {s['enclosed']:,} enclosed candidates    ·    {s['truncated']:,} truncated    ·    {s['unresolved']:,} unresolved")
            self.legend.setText(f"Native volume   {s['eligible_volume_um3']:,.1f} µm³ eligible    ·    All low-signal space {s['candidate_fraction']:.2%}    ·    Display only XY stride {c['stride']}    ·    Violet includes branching and truncated paths")
            self.voltype.setCurrentIndex(6)
        elif c['volume']:self.legend.setText(f"ROI candidate fraction {s['porosity']:.2%}    ·    Frame-connected {s['open_fraction']:.2%}    ·    No biological exterior assignment")
        else:
            self.legend.setText(f"Density {s['density_mm2']:.3f} /mm²    ·    Occupancy {s['occupancy']:.2%}    ·    Quality   teal eligible   /   amber unresolved   /   violet open    ·    PSNR {s['input_psnr']:.2f} → {s['filtered_psnr']:.2f} dB")
    def repaint_data(self,*args):
        if not self.data:return
        d=self.data;k=self.layer.currentText()
        if d['meta'].get('full') and (self.reference.currentIndex()>0 or k in ['Noisy','Processed','Markers']):
            self.status.setText('Full stack is a clean reconstruction. Use ROI mode for perturbations and intermediate layers.')
            self.reference.blockSignals(True);self.reference.setCurrentIndex(0);self.reference.blockSignals(False)
            if k in ['Noisy','Processed','Markers']:self.layer.setCurrentIndex(0);return
        if k in ('Partial paths','Spanning paths','Unresolved','Singleton flags'):
            if k=='Unresolved':q=d['state']==2
            elif k=='Singleton flags':
                l=d['instances'];q=(np.bincount(l.ravel())[l]==1)&(l>0)
            elif d['raw'].ndim==2:
                _,l,_,_=cv2.connectedComponentsWithStats((d['state']==3).astype('B'),connectivity=4)
                n=np.zeros(l.max()+1,'B')
                for edge in [l[0],l[-1],l[:,0],l[:,-1]]:n[np.unique(edge)]+=1
                n[0]=0;q=(n[l]==1 if k=='Partial paths' else n[l]>1)
            else:
                q=d.get('native_state',d['state'])==3 if k=='Partial paths' else d['networks']>0
                self.status.setText('Volume paths indicate face or network contact. Biological exterior remains unknown.')
            d[k.lower()]=q.astype('B')
        super().repaint_data(*args)
    def inspect(self,x,y):
        super().inspect(x,y)
        if self.data and self.data['meta'].get('full') and self.selected:
            t=self.data['table'].iloc[self.selected-1]
            self.pixel.setText(f"ID {self.selected}    ·    {['','Enclosed candidate','Unresolved','Acquisition face','Branch network'][int(t.state)]}    ·    {t.volume_um3:,.3f} µm³    ·    {t.surface_um2:,.2f} µm²")
    def render3d(self):
        if not self.data or self.data['raw'].ndim!=3:return
        i=self.voltype.currentIndex()
        if i>=6:
            try:
                from skimage.measure import marching_cubes
                import pyqtgraph.opengl as gl
                if self.gl is None:
                    self.gl=gl.GLViewWidget();self.holder.layout().itemAt(0).widget().hide();self.holder.layout().addWidget(self.gl)
                self.gl.clear()
                m=self.data['meta'];v=self.data['state'];sp=np.array([m['dz'],m['dy'],m['dx']])
                if i==6:
                    mask=v==0
                else:
                    f=D/m['key']/'context.npy'
                    if not f.exists() or not m.get('full'):
                        self.status.setText('Requires completed full stack domain analysis');return
                    mask=np.load(f)==(5 if i==7 else 6)
                    sp[1:]=16*self.catalog[m['key']]['dx']
                mask=mask[:round(len(mask)*self.clip.value()/100)]
                if not mask.any() or mask.all():self.status.setText('No interface in clipping range');return
                verts,faces,_,_=marching_cubes(mask.astype('f'),.5,spacing=sp,step_size=2,allow_degenerate=False)
                center=(np.array(v.shape)*np.array([m['dz'],m['dy'],m['dx']]))/2
                mesh=gl.GLMeshItem(vertexes=(verts-center)[:,::-1].copy(),faces=faces[:,::-1].copy(),smooth=True,shader='shaded',color=(.14,.77,.71,self.opacity.value()/100),glOptions='translucent')
                self.gl.addItem(mesh);self.gl.setCameraPosition(distance=float(2*max(center)*max(1.9,1.15*self.holder.width()/max(1,self.holder.height()))))
            except Exception:self.fail(traceback.format_exc());return
        else:super().render3d()
        if self.gl and self.data and self.data['raw'].ndim==3:
            import pyqtgraph.opengl as gl
            m=self.data['meta'];v=np.asarray(self.data['raw'].shape[::-1])*[m['dx'],m['dy'],m['dz']]
            if m.get('full'):
                c=self.catalog[m['key']];v[:2]=[c['X']*c['dx'],c['Y']*c['dy']]
            axis=gl.GLAxisItem();axis.setSize(*v);axis.translate(*(-v/2));self.gl.addItem(axis)
            self.status.setText('XYZ extent in µm   '+' × '.join(f'{x:.2f}' for x in v))
    def export(self):
        if not self.data or not self.exportBtn.isEnabled():return
        if not self.data['meta'].get('full'):return super().export()
        folder=QFileDialog.getExistingDirectory(self,'Export full stack measurements')
        if folder:
            p=Path(folder)/f'stack_{time.time_ns()}';p.mkdir()
            self.submit(lambda cancel:export_full(self.data,p),lambda _:self.status.setText(str(p)))
if __name__=='__main__':
    logging.basicConfig(filename=D/'desktop.log',level=logging.INFO)
    app=QApplication(sys.argv);w=Studio();w.show();QTimer.singleShot(100,w.start);sys.exit(app.exec())
