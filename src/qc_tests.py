"""QC unit, failure, pairing and numerical reference checks."""
from qc_stress import *
import unittest, tempfile, contextlib, io
from unittest.mock import patch
from scipy import signal
from skimage.segmentation import flood

class Controls(unittest.TestCase):
    def test_sobel_manual_kernel(self):
        a=np.random.default_rng(42).normal(size=(41,51)).astype('f')
        sx=np.outer([1,2,1],[-1,0,1])/8
        g=np.hypot(*[signal.correlate2d(a,m,mode='valid') for m in (sx,sx.T)])
        np.testing.assert_allclose(eng.gradient(a,(1,1))[0][1:-1,1:-1],g,atol=2e-7)
    def test_anisotropic_gradient(self):
        for sp in [(2.95,.312,.312),(.34,.156,.156)]:
            grid=np.indices((7,13,13))
            a=sum(grid[j]*s*c for j,(s,c) in enumerate(zip(sp,[1.,2.,3.])))
            g,_=eng.gradient(a,sp)
            np.testing.assert_allclose(g[1:-1,1:-1,1:-1],np.sqrt(14),atol=1e-5)
    def test_transverse_variance(self):
        for dz in [.34,.62,2.95]:
            dx=.156
            a=np.zeros((9,9,9));a[4,:,:]=np.arange(-4,5)
            g,_=eng.gradient(a,(dz,dx,dx))
            cross=g[:,4,4]
            self.assertAlmostEqual(float(np.average((np.arange(-4,5)*dz)**2,weights=cross)),dx*dx/2)
    def test_otsu_bin_equality(self):
        # Constant, integer and floating-point populations at the split.
        for dtype in [np.uint16,np.float32,np.float64]:
            a=np.array([0,1,1,2,2,9,9,10],dtype=dtype)
            t=eng.threshold_otsu(a)
            np.testing.assert_array_equal(a>t,a>2)
    def test_canny_hysteresis(self):
        m=np.zeros((9,11,11),bool);m[1:6,3,3]=True;m[7,4,4]=True
        seed=m.copy();seed[2:]=False
        np.testing.assert_array_equal(eng.follow(m,seed,nd.generate_binary_structure(3,3)),flood(m,(1,3,3),connectivity=3))
    def test_canny_step(self):
        a=np.zeros((128,128),'f');a[:,64:]=500
        # A non-tiled field isolates NMS from background correction.
        r=eng.detect(a,(1,1),1.,'Canny',grid=1)
        yy,xx=np.nonzero(r['edge'])
        self.assertEqual(len(xx),128)
        self.assertTrue((abs(xx-64)<=1).all())
    def test_otsu_independent(self):
        a=np.tile(np.r_[np.arange(10),np.arange(80,90)],12).astype('f')
        t=eng.threshold_otsu(a,nbins=1024)
        cost=lambda x:sum(float(np.var(y))*len(y) for y in (a[a<=x],a[a>x]) if len(y))
        self.assertAlmostEqual(cost(t),min(cost(k) for k in np.unique(a)),places=3)
    def test_watershed_support_and_neck(self):
        for n in [2,3]:
            a,t,sp=phantom('connected','base',n==3)
            mask=t>0
            labels,_=eng.bodies(mask,eng.distance(mask,sp),sp,.32,True)
            np.testing.assert_array_equal(labels>0,mask)
            self.assertEqual(labels.max(),2)
            self.assertEqual(nd.label(mask)[1],1)
    def test_empty_constant(self):
        self.assertTrue(np.isnan(scores(np.zeros(4,bool),np.zeros(4,bool))['dice']))
        for method in methods:
            for a in [np.ones((32,32)),np.zeros((5,32,32))]:
                r=eng.detect(a,(1,)*a.ndim,1,method)
                self.assertFalse(r['region'].any() or r['wall'].any())
    def test_boundary_and_weak_gap(self):
        a=np.zeros((128,128),'f')
        a[25:100,[20,98]]=100;a[[25,99],20:99]=100
        for method in methods:
            r=eng.detect(a,(1,1),.7,method,gap=0)
            self.assertTrue(r['region'][60,50])
            self.assertTrue(r['accessible'][0,0])
            b=a.copy();b[25,42:57]=.01
            q=eng.detect(b,(1,1),.7,method,gap=0)
            self.assertFalse(q['region'][60,50])
            self.assertTrue(q['accessible'][60,50])
            self.assertFalse(q['added'].any())
            q=eng.detect(a[:,32:],(1,1),.7,method,gap=0)
            self.assertFalse(q['region'][60,25])
    def test_exact_metrics(self):
        for name in ['irregular','touching','connected']:
            _,t,sp=phantom(name,'base')
            mask=t>0
            g=validate(dict(region=mask,boundary=eng.surface(mask),labels=t),t,sp)
            self.assertEqual(g['pq'],1)
            self.assertEqual(g['boundary_f1'],1)
            if name!='irregular':
                g=validate(dict(region=mask,boundary=eng.surface(mask),labels=mask.astype(int)),t,sp)
                self.assertEqual(g['merges'],1)
                self.assertEqual(g['instance_f1'],0)
    def test_ellipse_and_density(self):
        a=np.zeros((180,180),'uint8')
        cv2.ellipse(a,(80,70),(40,20),37,0,360,1,-1)
        r=eng.detect(np.zeros_like(a),(1,1),1,'Otsu',grid=1)
        r.update(region=a>0,labels=a)
        g,items=measure(r,.5,True)
        q=items[0]
        self.assertLess(abs(q['theta_deg']-37),1)
        self.assertAlmostEqual(q['a_um'],20,delta=.4)
        self.assertAlmostEqual(q['b_um'],10,delta=.4)
        self.assertAlmostEqual(q['theory_um2'],np.pi*200,delta=20)
        self.assertEqual(g['count'],1)
        self.assertAlmostEqual(g['density_mm2'],1e6/(180*180*.25))
        self.assertAlmostEqual(g['occupancy_pct'],100*a.mean())
    def test_psnr_and_rates(self):
        for peak in [4095,65535]:
            a=np.full((100,100),peak//2,'uint16')
            self.assertAlmostEqual(psnr(a,a+1,peak),20*np.log10(peak))
            for rate in C['rates']:
                b=corrupt(a,peak,rate,42)
                self.assertEqual((a!=b).sum(),round(a.size*rate))
                self.assertLessEqual(b.max(),peak)
                np.testing.assert_array_equal(b,corrupt(a,peak,rate,42))
    def test_nonmonotonic(self):
        f=pd.DataFrame(dict(key=['k']*4,method='m',reference='s',kind='k',seed=42,
          input_psnr=[np.inf,30,20,10],error_count=[0,10,11,7]))
        q=critical(f).iloc[0]
        self.assertEqual((q.last_pass_db,q.first_fail_db,q.recoveries),(30,20,1))
    def test_corrupted_input(self):
        for a in [np.full((64,64),np.nan),np.zeros((131,131))]:
            with self.assertRaises(ValueError):eng.detect(a,(1,1),1,'Sobel')
    def test_interrupted_write(self):
        with tempfile.TemporaryDirectory(dir=Q) as td:
            p=Path(td)/'probe.npz'
            compressed(p,probe=np.array([2]))
            with patch('os.replace',side_effect=OSError('injected')):
                with self.assertRaises(OSError):compressed(p,probe=np.array([0]))
            with np.load(p) as old:self.assertEqual(old['probe'][0],2)
            compressed(p,probe=np.array([3]))
            with np.load(p) as ok:self.assertEqual(ok['probe'][0],3)
    def test_split(self):
        for m in v.catalog().itertuples():
            rows=[pd.read_csv(Q/m.key/j/'native.csv') for j in C['split']]
            for g in rows:
                self.assertEqual(g.sha.nunique(),1)
                self.assertEqual(set(g.method),set(methods))
            a,b,c=[g.iloc[0] for g in rows]
            for u,w in [(a,b),(b,c)]:
                self.assertTrue(u.x+u.width<=w.x and u.y+u.width<=w.y)
                if m.Z>1:self.assertGreater(w.z-u.z,C['slab'])
    def test_pairing(self):
        for path in Q.glob('*/synthetic3.csv'):
            g=pd.read_csv(path)
            self.assertEqual(len(g),24)
            self.assertTrue((g.groupby('shape')[['ref','input_hash']].nunique()==1).all().all())
        g=pd.read_csv(Q/'synthetic2.csv')
        self.assertTrue((g.groupby(['shape','mode'])[['ref','input_hash']].nunique()==1).all().all())
if __name__=='__main__':
    buf=io.StringIO()
    result=unittest.TextTestRunner(stream=buf,verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Controls))
    (Q/'tests.txt').write_text(buf.getvalue())
    print(buf.getvalue())
    sys.exit(not result.wasSuccessful())


