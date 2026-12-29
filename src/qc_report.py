"""Generate review, orthogonal panels and a local traceability inventory."""
from qc_plots import *
import csv,html,re,nbformat
from PIL import Image as PIL
ROOT=v.ROOT
def read(n):return pd.read_csv(Q/(n+'.csv'))
def link(path,label):
    return '<a href="'+os.path.relpath(path,Q).replace(chr(92),'/')+'">'+html.escape(label)+'</a>'
def tab(t):return '<div class="scroll">'+t.round(4).to_html(index=False,border=0)+'</div>'
def img(name):return '<a href="'+name+'.png"><img loading="lazy" src="'+name+'.png" alt="'+name+'"></a>'
def views():
    for key in read('physical_native3').key.unique():
        f,axes=plt.subplots(3,5,figsize=(15,6),height_ratios=[2,1,1],layout='constrained')
        with np.load(Q/'physical'/key/'test1/slab.npz') as data:
            a=data['native']
            y=int(a[3].std(1).argmax());x=int(a[3].std(0).argmax())
            lo,hi=np.percentile(a,[.5,99.5])
            for i,sl in enumerate([np.s_[3],np.s_[:,y,:],np.s_[:,:,x]]):
                for j,k in enumerate(['native']+methods):
                    rgb=np.repeat(np.clip((a[sl].astype(float)-lo)/max(1,hi-lo),0,1)[...,None],3,axis=-1)
                    if j:rgb[data[k+'_wall'][sl]]=[.03,.8,.71]
                    b=axes[i,j]
                    b.imshow(rgb,aspect='auto' if i else 'equal',interpolation='nearest')
                    b.set_xticks([]);b.set_yticks([])
                    if not i:b.set_title(k)
                    if not j:b.set_ylabel(['XY','XZ','YZ'][i])
        f.suptitle(f'{key}   /   test1   •   material hypothesis, Z expanded    •    local Y={y} X={x}')
        save(f,key+'_3D')
def report():
    views()
    logs=pd.DataFrame([json.loads(f.read_text()) for f in sorted((Q.parent/'qc_v1').glob('0?_*.json'))])
    assert len(logs)==8 and logs.status.eq('PASS').all()
    write(logs,Q/'execution.csv')
    a=read('native');b=read('sensitivity');c=read('critical')
    out=[];w=out.append
    w("""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Hydrogel | scientific QC</title>
<style>body{font:16px/1.58 system-ui;background:#f4f7f5;color:#142e38;max-width:1250px;margin:auto;padding:3%}h1{font-size:2.5rem;line-height:1.15}h2{border-top:3px solid #117970;padding-top:.7em;margin-top:2em}a{color:#006863}nav{background:#123645;padding:14px;display:flex;flex-wrap:wrap;gap:15px}nav a{color:white}aside,details{background:white;border:1px solid #c5dcd5;padding:16px;margin:15px 0}aside{border-left:6px solid #bd7225}summary{cursor:pointer;font-weight:650}img{width:100%}.scroll{overflow:auto}table{border-collapse:collapse;font:14px system-ui}td,th{padding:7px;min-width:78px;text-align:right;border-bottom:1px solid #cfdddb}th{background:#dcece7}tr:nth-child(even){background:white}code{overflow-wrap:anywhere}li{margin:6px 0}</style><body id="top">
<small>HYDROGEL MICROSCOPY / INTERNAL VALIDATION / QC V2</small>
<h1>Are the measurements reliable enough to scale?</h1>
<aside><b>No.</b> A five-percent threshold change can erase an apparent opening. Clean synthetic area errors already exceed 10% in both noise references. Seven-plane native slabs provide no retained bodies. Hold full processing and biological morphometry.</aside>
<nav><a href="#design">Design</a><a href="#native">Native review</a><a href="#fit">Ellipse fits</a><a href="#metrics">Synthetic controls</a><a href="#volume">3D</a><a href="#noise">PSNR</a><a href="#coverage">Coverage</a><a href="#files">Files</a></nav>
<p>The <a href="https://docs.google.com/document/d/1KmemuoLpUv43S4-qweOa997Y31bKKKRAcuBosD4RkZs/edit">team assignment and draft</a> specifies Steps 1–3, a strict error above 10% and the report outline. The worked code uses rendered images. Its sample counts and 8-bit assumptions are excluded here. A separate professor-issued original was not found. The matrix is provisional against the available text.</p>
<h2 id="design">What was tested</h2>
<p>Native 640 × 640 calibration, test1 and test2 crops use upper left, middle and lower right origins. The paired widefield channels share coordinates. Confocal tests use 23%, 57% and 83% of the index span rounded to the nearest slice. The seven-plane tests are centered on test regions. New estimates use only the calibration crop. Within-field background and thresholds are part of inference. These are disjoint internal checks within previously viewed acquisitions, not independent samples. Depth and XY position vary together. Do not select settings here and then call these same cases independent tests.</p>
<p>The original V3 notebooks remain unchanged. The QC fork fixes a binning error exposed by an independent within-class-variance calculation. Skimage’s center of the chosen Otsu bin can split that bin in a strict pixel comparison. QC uses the representable predecessor of the next bin edge. Matched comparisons changed 486 of 960 candidate areas and 14 counts. The first QC pass in qc_v1 is retained as a failed baseline. The final implementation also uses an exact 2D EDT and keeps only gradient-supported ridge fragments. All QC comparisons disable explicit gap closure. Blur and intensity thresholds can still alter topology.</p>
<p>Calibration uses 2×2 diagonal difference MAD, native intensity ceiling and row profiles spaced by 16 pixels. Median half-prominence width W sets a provisional minimum core radius W and σ = max(W/6, pixel size/√2). The nearest odd variance-matched kernel is used for median and bilateral candidates. Bilateral range is twice the measured noise estimate. All share Gaussian smoothing and a log response above P10 unless testing linear contrast. Raw means no optional prefilter. Local P10 and 99.95th percentile clipping can remove weak material. The matched trials test these choices only where a comparison is recorded. No global optimum is asserted.</p>""")
    w(tab(read('calibration')[['key','z','dx','dz','peak','mean','p10','p995','noise','n_peaks','width_um','sigma','k']]))
    w(link(Q/'parameters.csv','Per-channel register with units, sensitivity and status'))
    w("""<h3>Methods and references</h3><p><a href="https://homepages.inf.ed.ac.uk/rbf/HIPR2/sobel.htm">Sobel</a> measures local derivatives, so noise and both sides of a wall can contribute. <a href="https://scikit-image.org/docs/stable/auto_examples/edges/plot_canny.html">Canny</a> adds suppression and hysteresis. Both QC paths thin gradients and reconstruct supported barriers. They can agree after reconstruction. <a href="https://scikit-image.org/docs/stable/auto_examples/segmentation/plot_thresholding.html">Otsu</a> separates histogram classes and cannot supply biological identity. <a href="https://scikit-image.org/docs/stable/auto_examples/segmentation/plot_watershed.html">Watershed</a> divides supported interiors by markers and negative physical distance. Shallow divisions merge by saddle prominence. A split can change density without changing occupancy.</p>
<p>Impulse outliers can dominate gradients. A <a href="https://homepages.inf.ed.ac.uk/rbf/HIPR2/median.htm">median filter</a> can suppress isolated impulses but change fine features. <a href="https://www.microsoft.com/en-us/research/publication/direct-least-squares-fitting-of-ellipses/">Direct least squares</a> constrains an algebraic conic fit to an ellipse. <a href="https://scikit-image.org/docs/stable/auto_examples/edges/plot_circular_elliptical_hough_transform.html">Elliptical Hough voting</a> can use edge evidence without a closed contour, but introduces a parameter search and an ellipse prior. It is reviewed only. We measure masks independently of ellipse fit quality.</p>
<h2 id="native">All five channels</h2>
<p>White shows native counts in a display window, cyan the provisional barrier, gold the candidate enclosure, magenta the fitted ellipse and red disagreement between 95% and 105% of the field threshold. Test1 and test2 are displayed even if empty. An apparent boundary may be an interface, wall, shadow or staining effect. Lateral access is unresolved. Weak pixels and unresolved residual space are stored as uncertain. Keep the network as the complement of the barrier separately from individual labels.</p>""")
    notes=['The dark and bright shading is ambiguous. A method can select shadows instead of lumens. Count is not defensible here.','Several rims survive but changes in the right-hand enclosure are visible in red. Confirm the location of material and fluid.','The first crop encloses a central opening. The second cuts a structure at the frame. An empty field result is not biological absence.','Inspect incomplete rims and whether dark regions connect beyond the field. The coarse axial interval adds a second uncertainty.','No candidate survives in either nominal crop. Earlier full-plane checks found large apparent openings. Truncation and rejection are possible explanations.']
    for k,n in zip(read('calibration').key,notes):
        w(f'<h3>{k}</h3><p>{n}</p>'+img(k))
        w(tab(a[(a.key==k)&(a.split!='cal')&(a.case=='bilateral')][['split','z','method','count','connected','network_cc','area_px2','occupancy_pct','density_mm2','uncertain_pct']]))
        w('<details><summary>Test1 prefilter comparison</summary>'+img(k+'_filters')+'</details>')
    w('<h3>Changes from ±5% intensity threshold</h3>')
    w(tab(b[b.case.isin(['low','high'])].groupby(['key','status']).size().unstack(fill_value=0).reset_index()))
    w("""<p>Paired comparisons include both directions. 38 of 80 are empty at both settings. Of the 42 remaining, four lose all candidates and five others change area or count by more than 10%. The 10% rule is a sensitivity flag here, not a biological tolerance. See sensitivity.csv for signed changes and separate gradient, hysteresis, scale, radius, contrast and inversion probes.</p>
<h3>Why Config 1 changes</h3><p>Repeating the exact Phase 1 P95 experiment reduced Bright components by 121 and DsRed components by 214. Loss of 1–4 pixel components accounts for 105 and 188 of these net changes respectively. Components of at least five pixels also decline. Fixed native thresholds show a similar effect. These counts cannot distinguish disappearance from merging. No claim that small components are noise is justified.</p>""")
    w(tab(read('C1_components')))
    w("""<h2 id="fit">Surface measurements</h2><p>External contours are fitted in native XY coordinates. Empirical area counts labeled pixels, theoretical area is πab. Report semi-axes, center, orientation clockwise from image +X modulo 180°, signed area difference and normalized radial RMS. The angle of a nearly circular object is unstable. Holes count against empirical area. Ellipses fit the external contour. Density is count per full image-window area. Occupancy is 100 × union area / window area. Truncation lowers coverage. No specimen-level denominator has been validated.</p>
<p>For the Config 2 test1 Otsu candidate, the fit gives 23,270.56 px² versus 23,231 pixels, a +0.17% difference. This is agreement with a computed mask. A poor segmentation can fit an ellipse closely.</p>""")
    w(tab(read('ellipses').query("split=='test1' and key=='C2_AF555' and case=='bilateral'")[['method','source_x','source_y','a_um','b_um','theta_deg','empirical_px2','theory_px2','relative_difference_pct','radial_rms']]))
    w("""<h2 id="metrics">Reference controls and equivariance</h2><p>Controlled synthetic bright shells use six shapes and known lobe IDs. A midpoint split is a convention. Exact Dice = 2TP/(2TP+FP+FN), IoU = TP/(TP+FP+FN). Surface F1 uses two directed fractions within 1 µm, allowing multiple matches. HD95 is the larger directed 95th percentile in µm and undefined with missing surfaces. The tolerance is below one Config 2bis axial interval. Disjoint IDs match only at IoU &gt; 0.5. Instance F1 = twice matches / total IDs. PQ replaces match count with summed matched IoU. Any multi-overlap registers as a potential split or merge. Sample SD uses n−1. Worst means minimum overlap or maximum error. Defined counts and both extrema are included in summary CSVs.</p>""")
    w(tab(read('synthetic2').groupby(['method','mode']).agg(Dice=('dice','mean'),SD=('dice','std'),worst=('dice','min'),boundary=('boundary_f1','mean'),instance=('instance_f1','mean'),missed=('missed','sum'),false_ID=('false_ids','sum')).reset_index()))
    w('<p>Equivariance compares F(Tx) with T(Fx) on common support. Compare descriptor count and area separately. Area should scale by s². Resampling and FOV effects remain in the measured descriptors. One 90° rotation is not proof of invariance. The averages below pool methods and channels descriptively. A zero denominator is undefined.</p>')
    w(tab(read('equivariance').groupby('transform').agg(wall=('wall_equivariance','mean'),region=('region_equivariance','mean'),defined=('region_equivariance','count'),area_ratio=('area_ratio','mean'),defined_area=('area_ratio','count')).reset_index()))
    w("""<h2 id="volume">Three-dimensional extension</h2><p>Each native check uses two 7 × 192 × 192 blocks. Bilateral operates on XY, followed by volumetric Gaussian filtering, calibrated derivatives and XYZ analysis. The corrected Sobel side tap along axis k is ¼(min spacing / spacing k)². This matches the physical second moment of the transverse smoothing, while derivative spacing remains native. Canny uses in-plane diagonals and axial face links, compared with 26 links. Distances use physical sampling. Watershed is face-connected. Surface samples are voxel-weighted, not physical mesh area. No interpolated plane is treated as observed.</p>
<p>All nominal slabs lack retained bodies. A controlled 1.45 µm shell is thinner than the 2.95 µm step of Config 2bis. We sample analytic masks on each grid, with an EDT-derived shell. Both discretization and configuration-specific settings contribute to failures. Do not infer native accuracy from these differences. Physical tables supersede the index-stencil comparison tables for 3D.</p>""")
    for k in read('physical_native3').key.unique():w(img(k+'_3D'))
    w(tab(read('physical_synthetic3').groupby(['key','method']).agg(Dice=('dice','mean'),SD=('dice','std'),worst=('dice','min'),surface=('boundary_f1','mean'),instance=('instance_f1','mean'),bias_pct=('size_bias_pct','mean')).reset_index()))
    w("""<h2 id="noise">Critical PSNR</h2><p>Salt and pepper targets 1, 5, 10, 20, 30 and 50% of pixels with common nested permutations and seeds 42 and 43. Existing black or saturated pixels may not change. PSNR = 10 log10(peak²/MSE) using the native peak and clean versus corrupted image before optional filtering. A zero MSE gives infinity. Output PSNR is recorded separately. Evaluate absolute relative error against a known synthetic value or, on native images, drift from the same clean pipeline. Count and density share one denominator, as do area and occupancy. Theoretical area totals include successful fits only. Missing fits and zero reference denominators are not successes.</p>
<p>Order tested points by decreasing input PSNR and report the first strictly greater than 10% violation, the preceding sample and later recoveries. A bracket is not a continuous threshold. All 48 synthetic area curves fail before noise injection. Config 2 native Otsu plus bilateral crosses 10% drift between about 13.16 and 10.15 dB on test1 for each seed. Median does not cross for that case. No real accuracy threshold can be inferred.</p>""")
    w(tab(c.groupby(['reference','metric','status']).size().unstack(fill_value=0).reset_index()))
    for k in read('impulse').key.unique():w('<details><summary>'+k+' • PSNR curves</summary>'+img(k+'_psnr')+'</details>')
    w("""<h2 id="coverage">Requirements and decision</h2><p>The matrix distinguishes available assignment text, additional QC and scientific blockers. Review labels, true wall identity, open channels and fit bias before new processing. The project still needs independent specimens, expert outlines, calibrated uncertainty limits and a professor-issued original to confirm completeness.</p>""")
    w(tab(read('requirements')))
    w("""<h2 id="files">Execution and appendix</h2><p>Each active notebook ran in its own local kernel. The six V3 files ran with redirected outputs. Segmentation notebooks reused copied checkpoints. The two QC notebooks use measured tables and recompute selected controls. The 960 segmentation evaluations were also run directly. Legacy notebooks with destructive or full-stack outputs were left unexecuted. The earlier failed test log is in qc_v1. Observed peak process working set was about 520 MiB during the volume experiments, 254 MiB in the field sweep and 242 MiB for the stress worker. These are separate process samples, not simultaneous aggregate limits. Compressed masks, table checkpoints and atomic replacement were tested. Use a new result directory when changing the QC settings. Existing checkpoints are not invalidated automatically.</p>""")
    w(tab(logs[['file','cells','images','seconds','status','cached']]))
    w("""<p>Reproduction order in the project .venv (scripts in src). Keep the original data and Phase 1 manifests in place. qc_native.py estimates settings and runs the field sweep. qc_stress.py generates noise and transformed images. qc_volume.py computes the index-stencil comparator. qc_physical.py runs the physical variant in a separate process. qc_tests.py runs the controls. qc_summary.py joins results and uses the frozen failed baseline for the bin audit. qc_register.py builds parameter and physical tables. qc_plots.py renders panels. qc_replay.py 01 02 03 04 05 06 07 08 executes the active notebooks. qc_report.py assembles this report. Each runner uses only bounded preprocessing. Notebook 01 streams whole-plane statistics.</p>""")
    for p in sorted(Q.glob('*.csv'))+[Q/'tests.txt',Q/'paths.csv']:w(link(p,p.name)+' &nbsp; ')
    w('</body></html>')
    (Q/'index.html').write_text('\n'.join(out),encoding='utf-8')
    paths=set(p for p in Q.rglob('*') if p.is_file())|{Q/'paths.csv',ROOT/'configs/qc_v1.json'}|set((ROOT/'src').glob('*.py'))|set((ROOT/'notebooks').glob('*_QC.ipynb'))|set((ROOT/'notebooks').glob('*_V3.ipynb'))
    with (Q/'paths.csv').open('w',encoding='utf-8-sig',newline='') as f:
        c=csv.writer(f);c.writerow(['absolute','relative'])
        for p in sorted(paths):c.writerow([p,p.relative_to(ROOT)])
    for path in re.findall('(?:src|href)="([^"]+)"',(Q/'index.html').read_text(encoding='utf-8')):
        if not path.startswith(('https:','#')):assert (Q/path).is_file(),path
    for p in Q.glob('*.png'):
        with PIL.open(p) as im:im.verify()
    print(len(paths),sum(p.stat().st_size for p in Q.rglob('*') if p.is_file())/2**20)
if __name__=='__main__':report()

