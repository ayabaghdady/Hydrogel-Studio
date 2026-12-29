"""Generate review HTML and verify local links and stage digests."""
from v4_summary import *
def report():
    parts=['''<!doctype html><meta charset="utf-8"><title>Hydrogel | V4 transfer audit</title>
<style>body{max-width:1180px;margin:auto;padding:3%;font:17px/1.55 system-ui;color:#183544;background:#f6faf9}h1{font-size:38px}h2{border-top:2px solid #289688;padding-top:1em}img{width:100%;margin:12px 0}table{background:white;border-collapse:collapse;font-size:14px}td,th{padding:7px;border:1px solid #dfebed;text-align:right}div{overflow:auto}a{color:#006e71}aside{background:white;border-left:5px solid #bf6329;padding:16px}</style>
<h1>V4 • Where geometry transfers and where it fails</h1>
<aside>Hold full processing. A controlled shell benchmark improved while most native fields yielded no closed candidates. There are no expert labels. Area, volume, boundaries and identity on native data remain unverified.</aside>
<p><a href="expert.html">Professor review • 30 marked questions</a> · <a href="requirements.csv">Coverage</a> · <a href="paths.csv">File inventory</a> · <a href="tests.txt">Tests</a></p>''']
    w=parts.append
    def show(df):
        w('<div>'+df.round(4).to_html(border=0,na_rep='—')+'</div>')
    def image(name):w(f'<img loading="lazy" src="{name}.png" alt="{name}">')
    w('''<h2>1. What changed</h2>
<p>V3 was recomputed on identical arrays using its original mid-plane scale, midpoint Otsu and configured closing. V4 uses the upper partition edge approached from below, precise 2D Euclidean distance, calibrated 3D transverse derivative weights, ridge support, and no gap closing. No dilation was used to compensate for an undersized pore. Instead the new interface rule excludes weak tails outside the strong material class. This can break genuine faint walls. All algorithms share this constraint, so their region scores are correlated.</p>
<p>Sobel retains strong suppressed gradient ridges. Canny uses interpolated directional suppression and hysteresis with XY diagonal and direct axial links. Otsu uses the intensity partition. Watershed partitions the connected candidate support by physical distance maxima and merges shallow saddles. Otsu and localized Watershed have identical material support. Displayed labels are alternative instances within the preserved network. Lateral contact means accessible, axial-only contact means partial when the radius guard passes. Neither establishes exterior identity. There is no independent specimen mask. Exclusion of lateral networks can reject internal channels crossing the crop.</p>
<h2>2. Calibration and independent checks</h2>
<p>The initial 1.15 grid endpoint is retained in ../v4. The expanded search used only translated circles, touching lobes and breached circles on the Config 2 grid in both dimensions. Seed 701. Selection excluded empty closed targets and false seals. Loss combines absolute percent size error, mean relative semi-axis error in 2D, plus 100 times the sum of absolute component and instance count errors and one minus instance F1. Open controls penalize any enclosure. The chosen 1.60 multiplier is a synthetic transfer hypothesis. No per-channel optimum has been demonstrated. A high loss can persist when connected lobes merge.</p>''')
    g=read('extended')
    show(g.groupby('factor')[['loss','false_seal','count_error','topology_error']].mean())
    image('diagnostic')
    w('''<p>After locking, four rotated families used seed 1917. Ellipse, elongated, irregular and joined shapes were excluded from tuning. Earlier pilots explored these families, so this is internal validation. Ground truth is the sampled synthetic raster. All errors are against that raster. Size bias is 100 × (predicted / reference − 1). Masks use exact overlap, boundary precision and recall use 1 µm and disjoint IDs match at IoU strictly above 0.5. Split and merge flags use any overlap, including a one-pixel disagreement. Blank metrics are undefined. Rows below average four cases. Full SD, ranges and counts are in geometry_stats.csv.</p>''')
    g=read('evaluation');g['abs_error']=g.size_bias_pct.abs()
    show(g.groupby(['dim','version','method'])[['size_bias_pct','abs_error','axes_error_pct','dice','boundary_f1','instance_f1','count_error','topology_error','missed','false','seconds']].mean())
    w('''<p>3D instance F1 fell from 0.938 to 0.813 despite improved volume agreement. A correct union can hide a merged pair. The axis diagnostic fits the largest external contour and has limited meaning for a joined network.</p>
<h2>3. Independent shell challenge and ablations</h2>
<p>Two offset lobes on physical coordinates use a 0.39 µm blur and noise seed 855. White outlines mark known target support. The open control has no complete target. Shading disrupts the enclosing shell. At 2.95 µm axial spacing even the baseline shell can disappear between samples. These acquisition-grid simulations do not estimate the actual microscope PSF.</p>''')
    image('failure')
    c=read('challenge')
    show(c[c.probe=='main'].groupby(['key','dim','mode'])[['size_bias_pct','matched','instances','closed','partial']].mean())
    w('''<p>In the Config 2 3D Sobel control, including weak tails moved bias from +0.76% to −16.89%. Doubling blur gave −7.07%. Radius removal and gradient threshold changes had little effect there. Closing was an ablation only. The grid probe compares a global background to local tiles. A separate specimen-mask contribution cannot be identified without an annotated extent.</p>''')
    show(c[(c.key=='C2_AF555')&(c.dim==3)&(c['mode']=='base')].pivot(index='probe',columns='method',values='size_bias_pct'))
    w('<h2>4. Native microscopy</h2><p>Each channel has one independent calibration crop and two evaluation crops from the same acquisition. Earlier exploration limits independence. Width is the median scanline estimate in µm. Sigma is the larger of width/6 and dx/√2. The minimum radius uses the full width as a provisional guard. These are scale proxies. Median uses k pixels. Bilateral uses k, spatial sigma/dx and range 2 × noise in DN after peak normalization. Native arrays remain the reference. Different Z or field context may change the intensity partition.</p>')
    show(pd.DataFrame(params).T[['dx','dz','bits','peak','p10','p995','noise','width_um','sigma','k']])
    n=read('native')
    show(n[n.tag.isin(['V3','V4'])].groupby(['key','kind','tag'])[['count','occupancy_pct','wall_pct','frame_pct','seconds']].mean())
    w('<p>The 1.60 transfer produced 36 empty raw runs out of 40. Secondary controls use an unscaled Otsu partition. Brightfield compares signed or absolute residuals after Gaussian background removal at four measured widths. Negative residuals yielded candidates in the first field. Polarity needs optical confirmation. Fluorescence compares linear, log and weak-tail support. None are ranked by count.</p>')
    for m in cat:
        w('<h3>'+m.key+'</h3>')
        image(m.key);image(m.key+'_controls')
        if m.Z>1:image(m.key+'_sections')
    w('<h2>5. Config 3 context and splitting</h2><p>Two complete 2048² planes and nine overlapping 1024² tiles each. Do not sum overlapping counts. Full planes use the locked transfer rule in the table. The images below are separate log controls at multiplier one. Colored IDs show different partitions of exactly the same support. Marker radii are nominal with a one-pixel minimum. No label count has been chosen for reporting as a biological count.</p>')
    p=read('planes')
    assert len(p)==240
    show(p[p.width==2048].pivot(index=['z','kind'],columns='method',values='count'))
    show(read('necks'))
    for z in [217,316]:image('C3_'+str(z));image('neck_'+str(z))
    w('<h2>6. Native volume limitations</h2><p>Nested 7×192², 13×256² and 19×320² crops share their center. At maximum context the dominant lateral path occupies roughly 94–96% of the field for Otsu. Removing the width guard recovers only small enclosed fractions. Config 3 has 64 tiny closed components totaling 1.10 µm³ plus 25 axial partials under this probe. A larger crop alone did not resolve continuity. Weak support changes the network and cannot distinguish open channels from poor contrast. The absence of accepted closures precludes a defensible surface rendering of complete pores. Compressed NPZs retain all three dimensions.</p>')
    v=read('volumes')
    show(v[v.method=='Otsu'][['key','probe','depth','width','closed','partial','closed_um3','largest_side_pct','wall_pct']])
    show(read('paired_volume').pivot(index=['key','method'],columns='version',values=['closed','partial','wall']))
    w('<h2>7. Transformation stability</h2><p>31° rotation, 13 px translation on both axes, scaling 1.2 and 0.8 with spacing divided by the factor, 75% contrast, and a 0.75–1.25 illumination ramp. Compare forward-warped masks with recomputed masks on common support eroded by four smoothing sigmas. Empty pairs have undefined Dice. Aligned descriptor deltas use common support, area in µm² and largest contour semi-axes in µm. Clipping can fragment an ID. These results do not prove invariance.</p>')
    show(read('alignment').groupby('transform')[['region_dice','wall_dice']].agg(['count','mean','std','min','max']))
    w('<h2>8. Impulse robustness</h2><p>Matched permutations and seeds 42 and 43 at 1, 5, 10, 20, 30 and 50 percent. Input PSNR is 10 log10(peak²/MSE) against the original. Synthetic measurements use known masks. Real measurements use each algorithm and filter’s own clean output. A sampled bracket runs from last pass to first error above 10 percent. An undefined baseline, failure at the first positive rate or non-monotone recovery must remain visible. Average bracket endpoints below summarize different curves and are not a universal critical PSNR.</p>')
    c=read('critical')
    show(c[c.metric=='error_area_px2'].groupby(['reference','kind','status']).agg(curves=('seed','size'),mean_last_pass_dB=('last_pass_db','mean'),mean_first_fail_dB=('first_fail_db','mean')))
    w('<h2>9. Verification and limitations</h2><p>Kernel tests re-read CZI fields and check fresh masks against saved arrays. Large sweeps are executed separately. Runtime is in seconds per call and peak working set is a process high water mark in MiB, shared across calls. Concurrent CPU load limits timing comparisons. Original V3, failed QC and pilot results were retained. No full dataset segmentation was run.</p>')
    show(read('execution'))
    show(n[(n.kind=='raw')&n.tag.isin(['V3','V4'])].groupby(['method','tag']).agg(mean_s=('seconds','mean'),max_s=('seconds','max'),peak_MiB=('peak_process_MiB','max')))
    w('<p>The <a href="https://docs.google.com/document/d/1KmemuoLpUv43S4-qweOa997Y31bKKKRAcuBosD4RkZs/edit">team copy</a> is the available brief. A professor-issued original could not be authenticated. In requirements.csv original columns document prior QC. See the last two columns for V4 coverage. Expert masks and an independent acquisition remain outstanding.</p>')
    w('<p>Reproduction in the project .venv uses scripts in src. Preserve results/v4 as the pilot. v4_review.py verifies it, locks the synthetic grid and scores rotation. v4_fields.py, v4_challenge.py, v4_locked.py and v4_native_controls.py generate field, shell, noise, context and polarity comparisons. v4_images.py, v4_sections.py, v4_diagnostics.py and v4_necks.py produce review panels. v4_books.py executes six kernels. v4_summary.py and v4_report.py aggregate. Run only a missing stage on resume, after verifying the hashes. Never substitute the earlier v4.py study settings for locked.json.</p>')
    for f in sorted(R.glob('*.csv')):w(f'<a href="{f.name}">{f.name}</a> · ')
    (R/'index.html').write_text('\n'.join(parts),encoding='utf8')
    for f in R.glob('*.png'):
        with Image.open(f) as im:im.verify()
    for f in R.glob('*.json'):
        if f.name in ['locked.json','complete.json']:continue
        for path,h in json.loads(f.read_text()).items():
            assert hashlib.sha256((e.root/path).read_bytes()).hexdigest()==h,path
    files=[f for f in R.rglob('*') if f.is_file() and f.name not in ['paths.csv','complete.json']]+list((e.root/'src').glob('*v4*.py'))+list((e.root/'notebooks').glob('*_V4.ipynb'))+[e.root/'configs/phase2_v4.json',D/'calibration.csv']
    pd.DataFrame(dict(absolute=files,bytes=[f.stat().st_size for f in files])).to_csv(R/'paths.csv',index=False)
    for f in R.glob('*.html'):
        for link in re.findall('(?:src|href)="([^"]+)"',f.read_text(encoding='utf8')):
            if not link.startswith('https'):assert (R/link).is_file(),link
    checkpoint('complete',files+[R/'paths.csv'])
    print('Verified',len(files),'artifacts',sum(f.stat().st_size for f in R.rglob('*') if f.is_file())/2**20,'MiB')
if __name__=='__main__':report()

