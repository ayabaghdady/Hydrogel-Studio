"""Display helpers for Studio. Scientific arrays are always read-only inputs here."""
from studio.workstation import *
from PySide6.QtGui import QPixmap,QPainter,QImage,QPen,QFont
from PySide6.QtCore import QRectF
from functools import lru_cache

F=D.parent/'definitive'
@lru_cache(maxsize=2)
def scores(source):
    q=pd.read_csv(F/(source+'_scores.csv'))
    return q[(q.key=='ALL') & (q['mode']=='auto')]
def benchmark(method,source,rate):
    q=scores(source)
    v=q[(q.method==B.RESEARCH.get(method,method))&(q.rate==rate)]
    return v.iloc[0].f1 if len(v) else np.nan
def db_text(value):
    return '∞ dB' if value==np.inf else f'{value:.2f} dB' if np.isfinite(value) else 'Undefined'
def value_text(v,fmt):
    return format(v,fmt) if pd.notna(v) else 'Undefined'
def panel(*items):
    w=QFrame();w.setObjectName('card');l=QVBoxLayout(w);l.setContentsMargins(11,8,11,8);l.setSpacing(4)
    for it in items:l.addWidget(it)
    return w
class Readouts(QWidget):
    def __init__(self,names):
        super().__init__();l=QHBoxLayout(self);l.setContentsMargins(0,0,0,0);l.setSpacing(6);self.labels=[]
        for name in names:
            v=label('–');self.labels.append(v)
            frame=panel(label(name,'muted'),v);l.addWidget(frame,1)
        self.setSizePolicy(QSizePolicy.Expanding,QSizePolicy.Fixed)
    def values(self,values,flags=()):
        for i,(w,t) in enumerate(zip(self.labels,values)):
            w.setText(t);w.setStyleSheet('font-size:17px;font-weight:bold;color:'+('#ffb469' if i in flags else '#65e2d4'))
            w.setToolTip('Exceeds the 10% relative error limit' if i in flags else t)
class Thumb(QWidget):
    def __init__(self,path):
        super().__init__();self.src=QPixmap(str(path));self.setMinimumHeight(66)
        self.setToolTip('Center crop of the archived overlay. Open the field for a full native view.')
    def paintEvent(self,event):
        p=QPainter(self);p.setRenderHint(QPainter.SmoothPixmapTransform)
        a=self.src.width();b=self.src.height();scale=max(self.width()/a,self.height()/b)
        x=self.width()/scale;y=self.height()/scale
        p.drawPixmap(QRectF(self.rect()),self.src,QRectF((a-x)/2,(b-y)/2,x,y));p.end()
class Mini(QWidget):
    def __init__(self,noise):
        super().__init__();self.setMinimumHeight(100);self.setSizePolicy(QSizePolicy.Expanding,QSizePolicy.Expanding);self.noise=noise
        if noise:
            self.data=[(str(r)+'%',benchmark('Modular','native',r)) for r in [1,5,10,20,30,50]]
        else:
            self.data=[(n,benchmark(n,'unseen',0)) for n in ['Modular','Watershed','Sobel','Canny','Otsu']]
    def paintEvent(self,event):
        p=QPainter(self);p.setRenderHint(QPainter.Antialiasing);h=self.height()/len(self.data)
        for i,(name,v) in enumerate(self.data):
            y=int(i*h+h*.5);x=46 if self.noise else 82
            w=self.width()-x-61
            p.setPen(QColor('#d2dfef'));p.drawText(0,y+5,name);p.drawText(x+w+8,y+5,f'{v:.1%}')
            for fraction,c in [(1,'#21364b'),(v,'#7cbaff' if self.noise else '#55dfce' if not i else '#378f95')]:
                p.setPen(Qt.NoPen);p.setBrush(QColor(c));p.drawRoundedRect(QRectF(x,y-4,w*fraction,8),4,4)
        p.end()
def dashboard(w):
    t=pd.read_csv(F/'coverage.csv');a=t[t.method=='Modular']
    cells=Readouts(['Native planes','Measured 2D sections','Synthetic object F1','Native F1 at 10% noise'])
    cells.values([str(a.planes.sum()),f'{a.sections.sum():,}',f'{benchmark("Modular","unseen",0):.2%}',f'{benchmark("Modular","native",10):.2%}'])
    cards=box()
    for (k,m),z,name in zip(w.catalog.items(),[0,0,112,82,359],['C1   Brightfield','C1   DsRed','C2   AF555','C2bis   AF555','C3   AF555']):
        b=button(name,lambda key=k,j=z:w.explore(key,j));b.setToolTip(f'Inspect {k} at Z {z}')
        n=m['Z'];dz=f"Z  {m['dz']:.3f} µm" if n>1 else 'Single plane'
        thumb=Thumb(D/k/f'overlay{z}.jpg');thumb.mousePressEvent=lambda e,b=b:b.click();thumb.setCursor(Qt.PointingHandCursor)
        tile=panel(thumb,b,label(f"{m['X']} × {m['Y']} px",'muted'),label(f"XY  {m['dx']:.4f} µm",'cyan'),label(f"{n} slices   ·   {m['dz']:.3f} µm" if n>1 else dz,'muted'))
        tile.layout().setStretch(0,1);cards.layout().addWidget(tile,1)
    w.recent=label('Select a field or start a workflow.','muted')
    shortcuts=box(w.recent,None)
    for i,title in [(3,'Detection'),(6,'Noise laboratory'),(8,'3D explorer')]:
        b=button(title,lambda i=i:w.nav.setCurrentRow(i));shortcuts.layout().addWidget(b)
        if i==3:b.setObjectName('primary')
    charts=box(panel(label('Synthetic accuracy   /   Clean object F1','cyan'),Mini(False)),panel(label('Native stability   /   Modular F1 vs clean','cyan'),Mini(True)))
    page=box(cells,box(label('Acquisition library','brand'),None,label('Production    Modular   /   Blind filtering','cyan')),cards,charts,shortcuts,vertical=True)
    page.layout().setStretch(2,5);page.layout().setStretch(3,4)
    return page
headers={'id':'ID','px':'Pixels','x_um':'X (µm)','y_um':'Y (µm)','area':'Area (µm²)','ellipse':'Ellipse area (µm²)','a':'Semi-major (µm)','b':'Semi-minor (µm)','angle_deg':'Angle (°)','x_px':'X (px)','y_px':'Y (px)','aspect':'Aspect ratio','perimeter':'Perimeter (µm)','radial_rms':'Radial RMS','tp':'True positives','fp':'False positives','fn':'False negatives','f1':'Object F1','iou':'Region IoU','mean_boundary_f1':'Boundary F1','mean_err_count':'Count error','mean_err_mean_area':'Mean area error','mean_err_mean_a':'Semi-major error','mean_err_mean_b':'Semi-minor error','volume_um3':'Volume (µm³)','surface_um2':'Surface (µm²)','density_mm2':'Density (/mm²)','area_um2':'Area (µm²)','runtime_s':'Runtime (s)','input_psnr':'Input PSNR (dB)','filtered_psnr':'Filtered PSNR (dB)','stability_f1':'Stability F1','stability_iou':'Stability IoU'}
def title(k):return headers.get(k,str(k).replace('_',' ').capitalize())
def format_table(w,d,rank=False):
    w.setHorizontalHeaderLabels([title(k) for k in d.columns])
    for j,k in enumerate(d.columns):
        pct=k in ('precision','recall','f1','iou','dice','mean_boundary_f1','occupancy','stability_f1','stability_iou') or k.startswith(('mean_err_','stability_err_','error_'))
        if not rank and not pd.api.types.is_float_dtype(d[k]):continue
        for i,v in enumerate(d[k].iloc[:w.rowCount()]):
            it=w.item(i,j)
            if pd.isna(v):it.setText('—')
            elif isinstance(v,(float,np.floating)):it.setText(format(v,'.2%' if pct else '.3f' if k in ('aspect','circularity','eccentricity','radial_rms') else '.2f'))
            if rank and d.iloc[i]['method']=='Modular':
                it.setForeground(QColor('#7ff5dc'));it.setBackground(QColor('#154343'));it.setToolTip('Selected production method')
    w.resizeColumnsToContents()
def comparison(w):
    if not w.paired:return
    idx=w.compareMetric.currentIndex();names=[u['meta']['method'] for u in w.paired]
    s=[u['summary'] for u in w.paired];rate=w.paired[0]['meta']['noise']
    if idx<4:
        vals=[q[['count','area_um2','occupancy','runtime_s'][idx]] for q in s]
        if idx==2:vals=[100*x for x in vals]
        note='Same native field, filter and noise realization. Counts are 2D sections.'
    else:
        vals=[100*benchmark(n,'unseen' if idx==4 else 'native',0 if idx==4 else rate) for n in names]
        note='Archived synthetic truth, clean with blind filtering.' if idx==4 else f'Archived native stability at {rate}% noise with blind filtering. No biological ground truth.'
    w.bars.clear();w.bars.setLabel('left',['Count','µm²','%','s','F1 %','F1 %'][idx])
    for j,v in enumerate(vals):
        if pd.notna(v):w.bars.addItem(pg.BarGraphItem(x=[j],height=[v],width=.48,brush=['#38cbbb','#7caaff'][j]))
    w.bars.setXRange(-.55,1.55,padding=0)
    w.bars.setYRange(0,100 if idx>=4 or idx==2 else max([1]+[v*1.1 for v in vals if pd.notna(v)]),padding=0)
    w.bars.getAxis('bottom').setTicks([[(j,n+'   '+(value_text(vals[j],',.0f' if idx==0 else ',.2f') if pd.notna(vals[j]) else 'Unavailable')) for j,n in enumerate(names)]])
    w.compareNote.setText(note)
def reset_camera(w):
    if w.gl is None or not w.data:return
    from PySide6.QtGui import QVector3D
    m=w.data['meta'];size=np.asarray(w.data['raw'].shape[::-1])*[m['dx'],m['dy'],m['dz']]
    if m.get('full'):
        c=w.catalog[m['key']];size[:2]=[c['X']*c['dx'],c['Y']*c['dy']]
    aspect=w.gl.width()/max(w.gl.height(),1)
    # Fit every physical corner inside the horizontal-FOV frustum.
    from itertools import product
    slope=np.tan(np.deg2rad(w.gl.opts['fov']/2))
    w.gl.setCameraPosition(pos=QVector3D(),distance=1.,elevation=31,azimuth=-61)
    view=w.gl.viewMatrix()
    required=[]
    for sign in product([-1,1],repeat=3):
        point=view.map(QVector3D(*(size*np.array(sign)/2)))
        required.append(1+point.z()+max(abs(point.x()),abs(point.y())*aspect)/(slope*.84))
    w.gl.setCameraPosition(distance=float(max(required)))
def light(w):
    import pyqtgraph.opengl as gl
    from pyqtgraph.opengl import shaders
    from PySide6.QtGui import QVector3D
    if w.gl is None:return
    for item in list(w.gl.items):
        if isinstance(item,gl.GLMeshItem):
            shader=shaders.ShaderProgram(None,[shaders.VertexShader("""
            uniform mat4 u_mvp; uniform mat3 u_normal;
            attribute vec4 a_position; attribute vec3 a_normal; attribute vec4 a_color;
            varying vec4 color; varying vec3 normal;
            void main(){normal=normalize(u_normal*a_normal);color=a_color;gl_Position=u_mvp*a_position;}"""),
            shaders.FragmentShader("""
            varying vec4 color; varying vec3 normal;
            void main(){vec3 n=normalize(normal);
            float lum=0.36+0.58*abs(dot(n,normalize(vec3(-0.45,0.65,0.9))));
            gl_FragColor=vec4(color.rgb*lum+0.09*pow(1.0-abs(n.z),2.0),color.a);}""")])
            item.setShader(shader)
        if isinstance(item,gl.GLAxisItem):w.gl.removeItem(item)
    m=w.data['meta'];s=np.asarray(w.data['raw'].shape[::-1])*[m['dx'],m['dy'],m['dz']]
    if m.get('full'):
        c=w.catalog[m['key']];s[:2]=[c['X']*c['dx'],c['Y']*c['dy']]
    for j,c in enumerate(['#ff907a','#73eab3','#7abfff']):
        a=-s/2;b=a.copy();b[j]+=s[j]
        w.gl.addItem(gl.GLLinePlotItem(pos=np.array([a,b]),color=QColor(c).getRgbF(),width=2,antialias=True))
        w.gl.addItem(gl.GLTextItem(pos=b,text='XYZ'[j],color=c,font=QFont('Segoe UI',12,QFont.Bold)))
    reset_camera(w)


class Triad(QWidget):
    """Fixed screen-size orientation key following the OpenGL camera."""
    def __init__(self,parent):
        super().__init__(parent)
        self.setAttribute(Qt.WA_TransparentForMouseEvents)
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.setGeometry(10,10,110,110);self.show()
        self.timer=QTimer(self);self.timer.timeout.connect(self.sync);self.timer.start(80);self.orientation=None
    def sync(self):
        if not self.isVisible():return
        opts=self.parentWidget().opts;state=(opts['elevation'],opts['azimuth'])
        if self.orientation!=state:self.orientation=state;self.update()
    def paintEvent(self,event):
        from PySide6.QtGui import QVector3D
        p=QPainter(self);p.setRenderHint(QPainter.Antialiasing);p.setFont(QFont('Segoe UI',11,QFont.Bold))
        matrix=self.parentWidget().viewMatrix()
        for i,col in enumerate(['#ff907a','#73eab3','#7abfff']):
            direction=matrix.mapVector(QVector3D(*np.eye(3)[i]))
            end=QPointF(direction.x(),-direction.y())
            origin=QPointF(55,55)
            p.setPen(QPen(QColor(col),3));p.drawLine(origin,origin+end*32)
            p.drawText(origin+end*45+QPointF(-5,5),'XYZ'[i])
        p.end()

