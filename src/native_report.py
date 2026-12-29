"""Validate and present the bounded native study."""
from native_panels import *
import re
from PIL import Image
def report():
    for name,num in dict(fields=80,legacy=40,original_adapted=40,statistics=15,calibration=378,stability=320,instances=180,volumes=48,context=5,expert_crosswalk=30,ablation=100).items():
        assert len(df(name))==num,name
    for f in N.glob('*.npz'):
        with np.load(f) as a:
            assert not (a['wall']&a['region']).any()
            if 'network' in a:assert np.array_equal(a['network'],~a['wall'])
            if 'labels' in a:assert np.array_equal(a['labels']>0,a['region']|a.get('partial',False))
    for f in N.glob('*.json'):
        if f.stem in ['locked','verified','complete']:continue
        for k,h in json.loads(f.read_text()).items():assert hashlib.sha256((N/k).read_bytes()).hexdigest()==h,k
    for f in N.glob('*.png'):
        with Image.open(f) as im:im.verify()
    parts=['''<!doctype html><meta charset="utf-8"><title>Hydrogel | Native adaptation</title>
<style>body{margin:auto;max-width:1160px;padding:3%;font:17px/1.53 system-ui;color:#162f3b;background:#f5f8fa}h2{border-top:2px solid #129085;padding-top:1em}div{overflow:auto}img{width:100%}td,th{background:white;padding:6px;border:1px solid #dfe5ec}table{border-collapse:collapse;font-size:14px}a{color:#036775}aside{background:white;border-left:5px solid #bd5520;padding:16px}summary{cursor:pointer;padding:12px;font-weight:bold}</style>
<h1>Native adaptation • material signal and pore identity</h1>
<aside>Hold quantitative analysis. Material labels became more repeatable on average. Their agreement with native intensity transitions deteriorated. No new evaluation field established a closed pore. No verified annotations were available.</aside>
<p><a href="../v4_review/expert.html">Numbered review fields</a> · <a href="expert_crosswalk.csv">New classifications at those points</a> · <a href="../v4_review/index.html">Preserved V4 evidence</a> · <a href="paths.csv">Inventory</a></p>
<h2>1. Why the original 36 failed</h2>
<p>On the original 640² raw fields, 32 empty outputs contained one or more enclosed low-signal components, all below the minimum radius. The other four had no enclosure. A scanline peak width is an intensity scale. Its use as a minimum pore radius has no independent support. Removing it accepts small, often pixel-scale holes. The 1.60 synthetic transfer and the new settings both retained only one DsRed candidate on one field across the four methods. Do not count this as four separate pores.</p>''']
    w=parts.append
    def show(d):w('<div>'+d.round(4).to_html(border=0,na_rep='—')+'</div>')
    def img(k):w(f'<img loading="lazy" src="{k}.png" alt="{k}">')
    show(df('legacy').query("method=='Otsu'").set_index(['key','split'])[['wall_pct','lateral_pct','raw_closed','max_radius','guard_um','accepted']])
    w('''<h2>2. Frozen channel choices</h2>
<p>Top-left 384² at Z fraction .23 for calibration. A and B use top-right and bottom-left at .43 and .72. Config 1 uses one plane. All share specimens with prior work. V4 smoothing and noise scales come from the top-left 640² calibration field. The sweep used 378 combinations. No template or pore count influenced selection. The proxy multiplies correlation of a material boundary band with strong smoothed native finite differences by material Dice after a 0.75–1.25 ramp. Negative correlations receive zero. Strong gradients use their own Otsu partition. Band radius is the larger of σ and dx. The proxy favors transitions and repeatability, including possible artifacts. It does not measure biological accuracy.</p>
<p>Compare raw, bilateral and median with V4 kernel k. Bilateral spatial σ is in µm and range σ is twice the noise estimate in DN. Relative signal uses (I−B)/(|B|+3 noise) with Gaussian background B at four calibration widths. Brightfield also tests signed residuals and reversed polarity. Reverse fluorescence is diagnostic only. The V4 4×4 background and fresh histogram remain image dependent. Factor multiplies the local Otsu estimate. The Config 2bis calibration-only extension declined beyond 1.60 and went empty at 3 and 4.</p>''')
    show(pd.DataFrame(choices()).T)
    w('''<h2>3. Native comparisons</h2><p>Rows A and B are previously unused evaluation crops in this study. The third row is the original numbered review field. White bar is 100 native pixels. Orange indicates putative material, purple a path to the crop face, cyan a rejected cavity and green a retained hypothesis. Exterior and interconnected voids can both reach the frame. DN histograms use independent binning. Field 0 is calibration. Background range is the spread of 8×8 tile tenth percentiles. Local span is median tile P90−P10. Peak width is a spatial signal proxy in µm. No physical wall thickness has been confirmed.</p>''')
    show(df('statistics').set_index(['key','field'])[['x','y','z','p01','p50','p99','noise','bg_range','local_span','peak_width_um']])
    for m in cat:
        k=m.key
        w(f'<h3>{k} • dx {m.dx:.4f} µm'+(f' • dz {m.dz:.3f} µm' if m.Z>1 else ' • 2D')+'</h3>')
        img(k)
        for suffix,title in [('_masks','Material and edge ablation'),('_sensitivity','Calibration, intensity and size sensitivity'),('_context','Full plane and crop A'),('_3d','3D XY, XZ, YZ')]:
            if suffix=='_3d' and m.Z==1:continue
            w('<details><summary>'+title+'</summary>');img(k+suffix);w('</details>')
    w('''<p>Full-plane Otsu used the same locked settings. No retained full-plane body crossed into A. Reclassifying identical pixels in isolation changes the material mask. Fixed tile count changes physical background scale, and per-field histograms change thresholds. These effects are confounded. Config 1 full planes include calibration pixels and serve only as diagnostics.</p>''')
    show(df('context').set_index('key'))
    w('''<h2>4. Shared intensity dependence</h2><p>Compare each method with Otsu on the same adapted input. The final strong-class intersection removes most hysteresis differences. Watershed partitions identical support. Weak support removes the intersection. Edge-only treats ridges as barriers and measures topological enclosure before size rejection. These are diagnostic holes. Edge-only has no material classification. Edge Dice against Otsu compares gradient ridges to an interior material perimeter, so displacement also reduces overlap. Distinct edge signals do not establish independent region detection.</p>''')
    b=df('ablation')
    show(b.groupby(['method','mode']).agg(wall_Dice=('wall_dice','mean'),edge_Dice=('edge_dice','mean'),raw_closed=('raw_closed','sum'),max_radius_um=('max_radius','max'),changed_pixels_mean=('changed_pixels','mean')))
    w('''<p>Relaxed Watershed support accepted one component each on Brightfield B and DsRed A. It also raised material coverage to 68.7% and 49.7%. Those changes could seal genuine openings. We retained the original support rule.</p>
<h2>5. Native repeatability</h2><p>Tests use 31° rotation, 13 px translation in both axes, 0.8× reduction with Gaussian prefilter, and an unseen 0.65–1.35 ramp. Intensities use bilinear interpolation, labels nearest neighbors. Compare transformed masks on common support eroded by four smoothing sigmas. Adjust dx, kernel and physical filtering during reduction. Reflected padding can still affect large background neighborhoods. Four nonempty region comparisons occurred only after reducing Brightfield A, all scoring zero. Empty pairs have undefined Dice. These measurements do not support pore invariance.</p>''')
    a=df('stability')
    stats=a.groupby(['key','model','transform'])[['wall','edge','region','network','wall_area_delta_um2','network_cc_delta']].agg(['mean','std','min','max','count'])
    stats.columns=['_'.join(q) for q in stats.columns]
    write('stability_stats',stats.reset_index())
    show(a.groupby(['model','transform'])[['wall','edge','region']].agg(['mean','std','min','count']))
    show(a.pivot_table(index='key',columns='model',values='wall'))
    show(df('fields').pivot_table(index='key',columns='model',values='transition_corr'))
    w('''<h2>6. Watershed and connectivity</h2><p>The only retained original DsRed region had one ID under all four additional probes. Earlier Config 3 log controls gave 20–575 IDs on Z217. <a href="../v4_review/necks.csv">Original neck study</a>. Controlled tests below use exact masks to isolate the partition step on each XY grid. A single ellipse, a doublet with two IDs and the identical doublet with one ID each receive twelve marker and saddle combinations. The doublet radius is 10 smoothing sigmas. Strict IoU above 0.5 matches disjoint instances. Split and merge flags count any intersecting IDs. No native split truth exists.</p>''')
    show(df('instances').groupby('shape').agg(trials=('key','size'),F1=('instance_f1','mean'),splits=('splits','sum'),merges=('merges','sum')))
    w('''<p>Each native volume uses 13 contiguous planes by 224², centered at the evaluation Z. Volumetric smoothing, gradients, distances and marker footprints use physical spacing. Any bilateral prefilter is XY per plane. A six-neighbor path reaches from first to last plane in every adapted mask. This may traverse exterior. Axial counts exclude lateral contact and precede the guard. Topology changes with 26-neighbor adjacency. No closed or axial-only structure survived the width guard. Config 2bis samples Z at 2.95 µm. Interpolation would not supply missing wall measurements.</p>''')
    show(df('volumes').query("mode=='native' and method=='Otsu'").set_index(['key','field'])[['dx','dz','network_cc','cc26','raw_closed','axial','lateral_pct','accepted','partial']])
    w('''<h2>7. Decision required</h2><p>Use the original blank TIFFs separately from predictions. Review points 1 and 2 for channel polarity and lumen identity, 3 for specimen extent, 4 for weak wall continuity, 5 for open neck identity and 6 for exclusion. Fallback points are comparisons only. Confirm whether the DsRed green candidate is a pore. Establish a minimum resolvable radius independently or mark unresolved holes. Decide when a doublet is one network versus two bodies. Do not infer this from label counts.</p>
<p>Only Matplotlib icons were found as PDFs. Please supply the professor-issued assignment. V4 ellipse, empirical and πab area, surface density, occupancy, six impulse rates and critical PSNR remain preserved. Volumes are supplementary. No additional noise benchmark or final morphometry was run.</p>
<p>Reproduction order in src using the project interpreter: native_adapt.py, native_fields.py, native_volume.py, native_stability.py, native_guard.py, native_panels.py, native_context.py and native_report.py. The phase reuses V4 geometry and metadata. Data are stored under results/native_adapt. Check complete.json before resuming.</p>''')
    for f in sorted(N.glob('*.csv')):w(f'<a href="{f.name}">{f.name}</a> · ')
    (N/'index.html').write_text('\n'.join(parts),encoding='utf8')
    files=[f for f in N.iterdir() if f.name not in ['paths.csv','complete.json']]+list((e.root/'src').glob('native_*.py'))
    write('paths',[dict(path=str(f),bytes=f.stat().st_size) for f in files])
    for link in re.findall('(?:href|src)="([^"]+)"',''.join(parts)):assert (N/link).is_file(),link
    mark('complete',files+[N/'paths.csv'])
    print('verified',len(files))
if __name__=='__main__':report()
