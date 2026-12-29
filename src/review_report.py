"""Validate and summarize the native review outputs."""
from review_features import *
from PIL import Image
import re
def build():
    for path in D.glob('*_done.json'):
        for k,h in json.loads(path.read_text()).items():assert sha(root/k)==h,k
    def read(name):return pd.read_csv(D/(name+'.csv'))
    a=read('parent');s=read('sweep');g=read('expert')
    assert len(a)==10 and len(s)==50 and len(g)==20 and len(read('features'))==164
    for name,q in s.groupby('name'):
        assert q.material_pct.is_monotonic_decreasing and q.accessible_pct.is_monotonic_increasing
        with np.load(D/(name+'_evidence.npz')) as z:
            assert (sum(z[k].astype(int) for k in ['complete','partial','unresolved','barrier'])==1).all()
    fig,ax=plt.subplots(1,3,figsize=(15,4))
    for name,q in s.groupby('name'):
        if name.startswith('C1') and name.endswith('1'):continue
        for u,y in zip(ax[:2],['material_pct','accessible_pct']):u.plot(q.factor,q[y],'.-',label=name)
    ax[0].set_title('Signal support (%)');ax[1].set_title('Path to image border (%)')
    for u in ax[:2]:u.set_xlabel('Multiplier');u.legend(fontsize=6)
    d=pd.read_csv(root/'results/native_adapt/guard.csv')
    for j,q in d[d.key=='C1_Bright'].groupby('field'):ax[2].plot(q.guard_um,q.components,'o',label='Field '+str(j))
    ax[2].axvline(5.555052,ls=':',color='gray');ax[2].set(xlabel='Guard (µm)',ylabel='Remaining cavities',title='Archived Brightfield guard samples');ax[2].legend()
    fig.tight_layout();fig.savefig(D/'threshold.png');plt.close(fig)
    parts=['''<!doctype html><meta charset="utf-8"><title>Hydrogel | Native evidence</title><style>body{max-width:1180px;margin:auto;padding:3%;background:#f4f8fa;color:#183541;font:17px/1.53 system-ui}h2{border-top:2px solid teal;padding-top:1em}img{width:100%}td,th{background:white;border:1px solid #dae7e8;padding:6px}table{border-collapse:collapse;font-size:14px}div{overflow:auto}a{color:#006768}aside{padding:16px;background:white;border-left:5px solid #b65b29}summary{cursor:pointer;padding:12px}</style>
<h1>Native review • illumination, interrupted rims and unresolved paths</h1>
<aside>For blind review open the <a href="ANNOTATION.md">guide</a> and <a href="../machine_learning/annotate.html">annotation editor</a> first. No biological labels or supervised learning were used. All proposed interiors are provisional.</aside>
<h2>1. Brightfield and DsRed</h2>
<p>Full-plane Brightfield median counts across an 8 × 8 grid range from 507 to 3256 DN. The ratio of tile-median IQR to pixel IQR drops from 0.836 to 0.159 after local correction. It is a spatial variation proxy that also responds to specimen anatomy. No flat-field reference is available. The retained DsRed outline in cyan defines a paired coordinate sample, independent of Brightfield segmentation. Its Brightfield P10–P90 spans 1034–1959 DN. Paired channel registration has not been independently certified.</p>
<img src="paired.png"><p>Comparing the dark, bright and absolute Brightfield residual hypotheses to local DsRed support favors a dark rim. At the unscaled partition the Dice values are 0.707, 0.046 and 0.489. This is cross-channel overlap only. Reversing polarity changes the partition, not the biology. Confirm the meaning of the dark perimeter and bright center before accepting a polarity.</p>''']
    w=parts.append
    def show(d):w('<div>'+d.round(5).to_html(border=0,na_rep='—')+'</div>')
    show(read('polarity'))
    w('''<h2>2. Which step removes candidates?</h2>
<p>V4 expert windows are 640². I reconstructed the complements of the saved material masks and verified pixel-for-pixel agreement after applying the radius test. Brightfield has one enclosed component per method before filtering, maximum inscribed radius 4.898 µm versus a guard of 16.665 µm. DsRed has three, one surviving, identical across methods. The shared strong-intensity intersection dominates distinct gradient ridges. Watershed partitions the same underlying support. A true entry for same_retained on two empty masks is only a code identity check.</p>
<p>The last two columns instead run independent Sobel and Canny edge barriers, local Otsu and the negative-residual Watershed support on that same image. Shared evaluation uses four-connected complement, no closure and no guard. The independent count precedes Watershed splitting. Edge maps and filled masks have different thickness, so their overlap is descriptive only. Both gradient branches produce zero enclosures on DsRed even though local Otsu produces four. Do not select a detector by count.</p>''')
    show(g.set_index(['key','method']))
    w('''<h2>3. Threshold and guard sensitivity</h2><img src="threshold.png"><p>For positive T and fixed response X, raising k shrinks the set X &gt; kT. All previously accessible paths through its complement remain available. Previously separated cavities can open to the exterior of the image. Enclosed component counts need not vary monotonically. This nesting was tested across five settings on eight distinct full planes. C1 windows share their parent plane. The local contrast response uses a Gaussian background of four prior peak widths and asinh of the residual divided by absolute background plus three noise scales. These are exploratory scales inherited from the earlier work.</p>
<p>The archived 384² Brightfield fields at 0.8× had maxima of 5.476 and 4.381 µm. The sampled 2σ guard of 5.555 µm is above both. This explains the zero at that setting. It supplies no calibrated lower bound for actual pore size. See <a href="../native_adapt/sweep.csv">original sweep</a>.</p>
<h2>4. Local loss of enclosure</h2><img src="breaks.png"><p>Yellow crosses mark visual probes. The cyan circle identifies one former rim pixel exposed to the open path at the next sampled multiplier. The reported pixel has the lowest response among lost rim pixels accessible from the probe. It need not be the unique cause of the break. The final column shows the original local signal. No geometry was filled. Areas describe thresholded support at the probe only. X and Y are zero-based native coordinates. Adjacent ratios use the central plane threshold.</p>''')
    show(read('breaks'))
    w('''<p>The selected DsRed and Config 2 probes open between 1.5× and 1.6×. Config 2bis opens between 1.2× and 1.3×. Both the crop and full plane lose enclosure. At the sampled Config 2 site the previous and following planes give 2.003× and 1.419×. Opposing evidence cannot certify a wall. These selected examples are not population estimates. The fifth DsRed probe and Config 3 probe reach the crop boundary throughout the sweep.</p>
<h2>5. Context and continuity</h2><p>Otsu thresholds are computed per complete parent plane. Green denotes an enclosed 2D component fully inside the crop. Blue means parent-enclosed but touching the crop edge, conservatively considered partial. Purple reaches the parent frame and is unresolved. Orange denotes signal support. No guard is applied. Tiny components are included and should not be counted as verified pores. Weak pixels fall in (0.4T,T], a diagnostic band borrowed from hysteresis. Green in the weak panel means the same XY pixel exceeds T on both adjacent planes. No registration adjustment or bridging was applied. Config 2bis samples every 2.95 µm, so correspondence is especially uncertain.</p>''')
    show(a.set_index('name'))
    w('<p>Config 3 parent enclosure covers just 0.056% at Z217 and 0.118% at Z316 at the nominal threshold. Its long arcs predominantly border frame-connected regions. An unresolved low-signal path cannot distinguish open hydrogel channels from exterior. A path reaching a crop edge alone does not establish a partial pore.</p>')
    for t in manifest.itertuples():
        w(f'<details><summary>{t.name} • Z{t.z} • full plane and crop</summary><img loading="lazy" src="{t.name}_context.png">')
        if (D/(t.name+'_paths.png')).exists():w(f'<img loading="lazy" src="{t.name}_paths.png">')
        w('</details>')
    w('''<h2>6. Random Forest inputs ready for review</h2><p>Each original 1024² plane crop was verified against its native TIFF. Fourteen base predictors include native DN, local contrast, physical gradient magnitude, Canny, normalized local means and standard deviations at σ and 2σ, Laplacian and minimum Hessian eigenvalue at both scales, structure tensor coherence and high-frequency RMS texture. Smoothing σ is inherited from channel calibration. Four extra maps for stacks use five adjacent native planes, central axial slope, neighbor difference, physically scaled volumetric standard deviation and 3D gradient. No synthetic Z interpolation. Coarse spacing can make the Gaussian effectively planar. These are central-plane predictors, not 3D segmentations.</p>
<p>features.csv contains full-map statistics. Feature archives retain the central 192² patch, offsets 416–607. Full arrays are generated by review_features.features. redundancy.csv uses Pearson correlations on every fourth row and column. High correlation flags potential duplication, not importance. Features computed on whole crops inherit boundary effects. Before training, recompute on grouped training sources with appropriate halos and training-only calibration. No probability map or fitted normalization exists.</p>''')
    for key in params:w(f'<details><summary>{key} • features</summary><img loading="lazy" src="{key}_features.png"></details>')
    w('<h2>Review decision</h2><p>Confirm polarity, rim continuity, candidate identity and whether open networks may be partitioned. Keep the two C1 modalities paired and all acquisitions in development pending specimen provenance. No training or full run. See <a href="mask_pairs.csv">blank mask pairs</a> and <a href="inventory.csv">inventory</a>.</p>')
    for f in sorted(D.glob('*.csv')):w(f'<a href="{f.name}">{f.name}</a> · ')
    (D/'index.html').write_text('\n'.join(parts),encoding='utf8')
    files=[f for f in D.rglob('*') if f.is_file() and f.name not in ['inventory.csv','checkpoint.json']]+list((root/'src').glob('review_*.py'))+list((ML/'native').glob('*.tif'))
    pd.DataFrame([dict(path=f.relative_to(root).as_posix(),bytes=f.stat().st_size) for f in files]).to_csv(D/'inventory.csv',index=False)
    for link in re.findall('(?:src|href)="([^"]+)"',''.join(parts)):assert (D/link).is_file()
    for f in files:
        if f.suffix=='.png':
            with Image.open(f) as im:im.verify()
    stamp(D,'checkpoint',files+[D/'inventory.csv'])
    print('verified',len(files))
if __name__=='__main__':build()
