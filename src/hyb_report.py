"""Aggregate development evidence with no supervised scores."""
from hyb_audit import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
import re
def build():
    for d in [ML,H]:
        for path in d.glob('*.json'):
            if path.name=='progress.json':continue
            for k,h in json.loads(path.read_text()).items():
                assert sha(root/k)==h,k
    q=pd.read_csv(H/'probe.csv')
    a=pd.read_csv(H/'classical.csv')
    s=pd.read_csv(H/'sizes.csv')
    assert len(q)==480 and len(a)==40 and a.tiled_error.max()==0
    z=q[q.rate>0]
    assert set(z.rate)==set(core.cfg['noise_rates'])
    fig,ax=plt.subplots(1,3,figsize=(15,4))
    for j,k in enumerate(['native','median']):
        for name,g in z[z.pre==k].groupby('method'):
            b=g.groupby('rate').barrier_dice.mean()
            ax[j].plot(100*b.index,b,'o-',label=name)
        ax[j].set(xlabel='Impulse rate (%)',ylabel='Mean barrier Dice',title=k+' • own clean reference',ylim=(0,1.05))
        ax[j].legend(fontsize=8)
    t=a[a.method=='Watershed']
    for _,r in t.iterrows():
        ax[2].plot([.5,1,2],r[['IDs_0.5','IDs_1','IDs_2']].values.astype(float),'o-',label=r.key+' '+str(r.field))
    ax[2].set(xlabel='Saddle depth / sigma',ylabel='Proposed IDs',yscale='log',title='Watershed • fixed support')
    ax[2].legend(fontsize=6,ncol=2)
    fig.tight_layout();fig.savefig(H/'robustness.png');plt.close(fig)
    out=['''<!doctype html><meta charset="utf-8"><title>Hydrogel | Before supervised learning</title>
<style>body{max-width:1160px;margin:auto;padding:3%;font:17px/1.53 system-ui;color:#122f40;background:#f6faf8}h2{border-top:2px solid #188c78;padding-top:1em}img{width:100%}td,th{background:white;border:1px solid #cee2e3;padding:6px}table{border-collapse:collapse;font-size:14px}div{overflow:auto}a{color:#056563}aside{background:white;border-left:5px solid #af5b25;padding:16px}</style>
<h1>Native classical candidates and annotation readiness</h1>
<aside>Stop for independent review. There is no verified biological training or test reference. These are unfiltered proposals, including tiny holes. None are accepted as true pores. Reviewers should use the blind interface before looking at predictions.</aside>
<p><a href="../machine_learning/annotate.html">Open annotation interface</a> · <a href="../machine_learning/README.md">Protocol</a> · <a href="../machine_learning/manifest.csv">Source manifest</a> · <a href="paths.csv">File inventory</a></p>
<h2>Audit and independence</h2>
<p>The existing 20 notebooks, configuration and source inventory, Phase 1 tables, V3, QC, V4 and native reports informed this design. Prior V4 rejected all small cavities in 32 of 36 empty runs. Adapted Sobel and Canny had material Dice above 0.998 against Otsu. Earlier native crop versus full-field agreement ranged from 0.398 to 0.794. No prior implementation was replaced. Original PDF absent. The existing 2D ellipse and area, density, occupancy and critical PSNR requirements remain in force. See <a href="../v4_review/requirements.csv">prior provisional coverage</a>.</p>
<p>The acquisition XML digest matched the previous exploration for each channel. Data use the original bit ceilings. Phase 1 covered 725 planes including both Config 1 channels. Config 2 and 2bis share echan3-02 naming, 20× magnification and XY spacing, and differ by about 16 minutes, objective NA and axial step. Config 3 shares the echan3 stem. Translation-only registration after slight smoothing and windowing gives limited alignment. The shifts differ across depths. Similarity does not establish specimen identity. Do not assign these acquisitions to independent test groups.</p>''']
    def show(d):out.append('<div>'+d.round(4).to_html(border=0,na_rep='—')+'</div>')
    show(pd.read_csv(ML/'acquisition.csv')[['key','X','Y','Z','bits','dx','dz','NA','date']])
    show(pd.read_csv(ML/'alignment.csv'))
    out.append('''<img src="../machine_learning/alignment.png"><p>Shifts are applied to Config 2bis in pixels. The best of four controls offset the estimated translation by ±128 pixels on one axis. These are exploratory correlations on the same images used to estimate translation.</p>
<h2>Classical branches</h2>
<p>Ten 1024² development fields. The two Config 1 views overlap spatially within each modality. On each field local relative signal is asinh((I−B)/(|B|+3 noise)), with Gaussian background B at four prior peak widths and smoothing at the inherited physical sigma. The noise floor limits amplification in dark regions. The fixed physical kernel avoids image-size-dependent background tiles. This transform is provisional, particularly for transmitted light. It mitigates gain changes but does not estimate a biological attenuation curve. The Phase 1 depth P99 trajectories are non-monotone, so no exponential restoration was applied.</p>''')
    show(pd.DataFrame(params).T[['dx','noise','sigma','width_um']])
    out.append('''<p>Sobel uses physically scaled, nonmaximum-suppressed gradient maxima above a gradient histogram threshold. Canny adds hysteresis at the V4 lower ratio 0.4. Neither uses the intensity material mask. Otsu partitions the signed response. Watershed partitions enclosed negative residuals by calibrated distance peaks at a two-sigma neighborhood and saddle merging at 0.5, 1 and 2 sigma. Brightfield polarity remains hypothetical. No gap closure or minimum-radius filter is applied. Four-connected complement reaching the edge remains open and unresolved. ID zero can include both open paths and barriers, stored separately.</p>
<p>Whole-field and 512² tile filtering matched exactly in all ten windows. Halos cover the finite support of both filters. Histogram, hysteresis and topology are calculated once on the assembled field. Arbitrary standalone crops still have different thresholds and border topology. Keep parent coordinates and trim after segmentation. No invariance to independent cropping is claimed.</p>''')
    show(s.groupby('method')[['ids','one_pixel']].sum())
    out.append('<p>Config 1 DsRed has visible rims but no closed Canny components. Config 3 contains long truncated arcs. At Z316 Canny produces 10,562 cavities, median size two pixels. These outcomes show both broken boundaries and small accidental loops. Watershed counts vary with saddle depth. The totals combine overlapping fields and have no morphometric interpretation.</p>')
    for key in params:out.append(f'<h3>{key}</h3><img loading="lazy" src="{key}.png">')
    out.append('''<h2>Robustness probes</h2><img src="robustness.png">
<p>Five central 384² samples, four methods and two preprocessing paths. Each barrier mask is compared to its own clean result. Geometric probes use common support eroded by four smoothing sigmas, nearest label mapping, bilinear intensity sampling and antialiasing at 0.8 scale. Other probes use 31 degrees, 13 pixel displacement, 0.75 contrast, a 0.65–1.35 ramp and 0.5 gain. Reduced gain alone is not measured axial attenuation. Empty pairs have undefined overlap. Edge barriers and filled material have different thickness so their Dice scores cannot rank pore accuracy.</p>''')
    show(q[q.rate==0].pivot_table(index=['pre','method'],columns='test',values='barrier_dice'))
    show(z.groupby(['pre','rate'])[['input_psnr','barrier_dice']].agg(['mean','std','min']))
    out.append('''<p>Seed 42, matched impulse locations, native ceiling and input PSNR in dB. Median kernel follows the earlier physical calibration. Barrier area drift is a diagnostic only. Critical pore PSNR and mask accuracy require independent verified measurements. The previous synthetic critical PSNR remains a separate experiment.</p>
<h2>Pending supervised work</h2>
<p>Obtain a specimen log, assignment PDF, reviewed masks, independent validation and test material, and rules for necks, polarity and exterior. Drafts are excluded. The current environment lacks scikit-learn and the OpenCV RTrees binding. No installation or training was attempted. Compare training-only intensity scaling, physical neighborhood statistics, multi-scale derivatives, texture, edge and adjacent-slice features by validation-only grouped ablation. Keep fluorescence and brightfield separate initially. Test probability-assisted boundaries and watershed markers only after a supervised baseline. No real performance, confusion matrix or probability maps exist. Preserve V4 volumes until 2D validity is established.</p>''')
    for f in sorted(H.glob('*.csv')):out.append(f'<a href="{f.name}">{f.name}</a> · ')
    (H/'index.html').write_text('\n'.join(out),encoding='utf8')
    files=[f for d in [ML,H] for f in d.rglob('*') if f.is_file() and f.name not in ['paths.csv','progress.json']]+list((root/'src').glob('hyb*'))+list((root/'notebooks').glob('09_*'))+list((root/'notebooks').glob('10_*'))+[root/'configs/hybrid_review.json']
    pd.DataFrame([dict(path=f.relative_to(root).as_posix(),bytes=f.stat().st_size) for f in files]).to_csv(H/'paths.csv',index=False)
    for link in re.findall('(?:src|href)="([^"]+)"',''.join(out)):assert (H/link).is_file()
    for f in files:
        if f.suffix=='.png':
            with Image.open(f) as im:im.verify()
    stamp(H,'progress',files+[H/'paths.csv'])
    print(len(files),'artifacts verified')
if __name__=='__main__':build()
