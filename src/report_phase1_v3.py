from pathlib import Path
import pandas as pd, os, html, re,csv
R=Path(__file__).resolve().parents[1]
D=R/'results/phase1_v3'
P=D/'preprocessing'
V=D/'validation'
dest=V/'index.html'
files=V/'paths.csv'
def df(f):return pd.read_csv(f,float_precision='round_trip')
pars=df(V/'parameters.csv')
fil=df(P/'filters.csv')
vol=df(P/'volumes.csv')
pts=df(V/'points.csv')
access=df(P/'access.csv')
cat=df(D/'exploration/acquisition.csv')
out=[]
w=out.append
def ref(p):return os.path.relpath(p,V).replace(os.sep,'/')
def link(p,s):return f'<a href="{ref(p)}">{html.escape(s)}</a>'
def fig(p,cap):
    assert p.is_file()
    w(f'<figure><figcaption>{cap}</figcaption><a href="{ref(p)}"><img loading="lazy" alt="{cap}" src="{ref(p)}"></a></figure>')
def tab(t):
    w('<div class="scroll">'+t.to_html(index=False,float_format=lambda x:f'{x:.6g}',border=0)+'</div>')
w("""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Hydrogel | Phase 1 validation</title>
<style>body{margin:0 auto;padding:2em 4%;max-width:1180px;background:#f5f8f8;color:#18323a;font:17px/1.53 system-ui}h1,h2{line-height:1.15;letter-spacing:-.03em}h1{font-size:2.6em}h2{border-top:3px solid #16625c;padding-top:.7em;margin-top:2em}a{color:#006b68}nav{background:#11343e;padding:14px;display:flex;flex-wrap:wrap;gap:20px}nav a{color:white}figure,details,aside{margin:18px 0;background:white;padding:14px;border:1px solid #d5e0df}img{width:100%;height:auto}summary,figcaption{font-weight:650;cursor:pointer}table{border-collapse:collapse;font:14px system-ui;white-space:nowrap}td,th{padding:7px;text-align:right;border-bottom:1px solid #c9dbda}th{background:#dcebe8}tr:nth-child(even){background:white}.scroll{overflow:auto}li{margin:7px 0}code{overflow-wrap:anywhere;font-size:13px}small{color:#45656d}aside{border-left:6px solid #cb8528}@media print{figure{break-inside:avoid}nav{display:none}}</style>
<body id="top"><small>HYDROGEL MICROSCOPY &nbsp; / &nbsp; PHASE 01 &nbsp; / &nbsp; VALIDATION</small>
<h1>What survives preprocessing?</h1>
<aside><b>All 132 tile comparisons reproduced.</b> The smaller bilateral filter is the leading review candidate. Keep the native fields alongside it. No trial demonstrates preservation of physical pore dimensions or network connectivity. No pore masks, biological labels or accuracy estimates were created.</aside>""")
w('<nav>'+''.join(f'<a href="#{k}">{k}</a>' for k in cat.key)+'<a href="#checks">Execution</a><a href="#paths">All paths</a></nav>')
w("""<p>Jump to a channel. Open a depth row for all 12 candidates and measurements. Click any figure for its full PNG. Native panels are display renderings of the original CZI counts. The linked CZI files remain the quantitative reference. The rendered JPEG snapshots played no role.</p>
<h3>What changed since the original notebooks</h3>
<ul><li>Embedded XML and native subblock dimensions replaced unsupported file attributes. Full-plane statistics now span 725 planes. Nominal spacing comes from the acquisition metadata. It does not measure optical resolution.</li>
<li>Two widefield channels and three depths per confocal stack replaced the single Config 2 Z98 calibration. Typical-contrast tiles limit cost but omit much of the field and the most extreme depths.</li>
<li>Native ceilings of 4095 and 65535 replace universal 16-bit scaling. Signal widths guide spatial scales. Bilateral range uses twice the tile high-frequency MAD estimate with a one-count floor. This estimate includes texture.</li>
<li>PSNR is fidelity to the measured image. We also compare weak peaks, positional drift, width, connected bright clusters and enclosed complements. Lower variation may reflect blur.</li>
<li>Three 17-plane blocks test anisotropic smoothing. The original notebooks show XY/XZ. This supplement adds YZ at the maximum-variation native column, verifying the three axial differences per block against the saved results. Z is stretched for readability. No interpolation creates extra measured planes.</li></ul>
<h3>How to read the expert panels</h3>
<p>Numbered points were selected algorithmically from the saved middle-plane diagnostics. These examples intentionally test uncertain cases. Coordinates are zero-based original X,Y. The zooms are 300 × 300 native pixels. DN means native digital count. Signal decisions use a smoothed contrast cue and therefore differ from raw DN.</p>
<ol><li><b>Enclosed at P90.</b> Is this a real lumen? Each marked example becomes frame-accessible at P95. Trace it through Z where available.</li><li><b>Strong cue.</b> Confirm what the fluorophore labels and whether to measure the inner boundary, wall center or full material width. Brightfield has no fluorescent label.</li><li><b>Frame access.</b> Identify exterior fluid versus an open channel, truncated lumen or weakly labeled material. The frame alone cannot decide.</li><li><b>Weaker cue.</b> Does the signal between P90 and P95 represent a thin wall, texture, spillover or an opening? Mark uncertain regions explicitly.</li></ol>
<p>Signal overlays show a relative amber band and strong cyan signal with a coarse pink contrast envelope. The separate access diagrams use white signal, blue frame access, ochre enclosure and green neighborhood outlines. Neither candidate defines the specimen. P90 and P95 are rank probes and impose signal fractions even in low contrast.</p>""")
notes=[
'The upper edge example places points 1 and 2 only a few pixels apart. Their contrast may arise from a shadow or brightfield interface. The field darkens leftward and 1.09% reaches 4095. Request flat and dark fields and verify alignment with DsRed. Keep raw primary. The large connectivity change argues against automatic smoothing.',
'Point 1 lies inside a bright rim, but the interior itself has a gradient. Check whether fluorescence marks a polymer interface or penetrates the interior. Point 4 may be diffuse signal. Keep raw primary and check the bilateral candidate against real outlines before use.',
'Point 1 has 48 DN and point 3 has 20 DN. Both are dark despite very different surroundings. The weak branch at 4 needs a continuity check. Review the smaller bilateral result first. Extra Z smoothing reduced weak retention on this tile.',
'The interrupted-looking rim around points 1 and 2 and the faint arc at 4 warrant review. Compare Z14 with Z129. Parameter transfer is risky. A 2.95 µm step leaves the tested axial kernel effectively inactive. Avoid inferring cross-slice closure.',
'Point 2 sits on a textured ridge. Point 4 lies close to a truncated structure. Verify whether roughness is real and whether the object exits the field. Bilateral preserves many peaks but changes fine connectivity, especially at Z38.']
for index,m in enumerate(cat.itertuples()):
    k=m.key;z=m.Z//2;tag=f'{k}_z{z}'
    w(f'<h2 id="{k}">{m.config} · {m.channel}</h2><a href="#top">Back to overview</a> · '+link(R/m.source,'Original CZI')+f'<p>{m.X} × {m.Y} × {m.Z} planes · {m.bits} bit · {m.dx:.8g} µm/px · {m.objective}</p><aside>{notes[index]}</aside>')
    fig(D/'exploration'/(k+'.png'),'01   Native acquisition, histograms and spatial or depth profiles')
    fig(V/(tag+'_pair.png'),'02   Native tile and smaller bilateral candidate at identical display limits')
    w('<h3>Bilateral 1 settings by depth</h3><p>OpenCV bilateralFilter on float32 divided by peak, BORDER_REFLECT, output multiplied by peak. Exact input values are in '+link(V/'parameters.csv','parameters.csv')+'.</p>')
    sub=pars[pars.key==k]
    tab(sub.drop(columns=['key','verified_candidates']))
    w('<p>Noise and counts below use each sampled tile. Weak fraction is the proportion of lower-half raw peak prominences matched within half an original width and retaining at least half the prominence. Width and shift are median absolute differences on matched scanline peaks. A median of zero can hide outliers. P95 clusters use eight neighbors, enclosed complements use four and exclude border contact. Both use a separate percentile per image.</p>')
    g=fil[fil.key==k]
    tab(g[g.method.isin(['Raw','Bilateral 1','Gaussian 1'])][['z','method','noise_dn','weak_fraction','width_median_abs_um','shift_um','clusters95','enclosed95']])
    for u in sub.itertuples():
        mid=u.z==z
        w('<details'+(' open' if mid else '')+f'><summary>Z{u.z} · all candidates and metrics</summary>')
        if not mid:fig(V/f'{k}_z{u.z}_pair.png','Original versus Bilateral 1')
        fig((P if mid else V)/f'{k}_z{u.z}_filters.png','03   All 12 views, shared display window')
        tab(g[g.z==u.z].drop(columns=['key','z']))
        w('</details>')
    fig(P/(tag+'_profile.png'),'04   Native scanline, profiles and histograms')
    fig(V/(k+'_points.png'),'05   Expert examples • see the four questions above')
    tab(pts[pts.key==k].drop(columns=['key']))
    fig(P/(tag+'_support.png'),'06   Spatial background, candidate support and uncertainty band')
    fig(P/(k+'_access.png'),'07   Threshold sensitivity of apparent enclosure')
    tab(access[access.key==k].drop(columns=['key']))
    if m.Z>1:
        fig(V/(k+'_orthogonal.png'),'08   Native, XY and XYZ Gaussian • cyan XZ line, orange YZ line')
        tab(vol[vol.key==k].drop(columns=['key']))
    else:w('<p>One physical plane. XZ, YZ and volumetric filtering are unavailable.</p>')
w("""<h2 id="checks">Execution and limits</h2><p>The saved notebooks have four and five executed code cells with no error outputs. All 28 original saved plots matched their embedded PNG bytes. Five extra images are rendered previews. The Markdown explains methods and caveats. The channel decisions, numbered annotations, extra depth plots and YZ are in the reports or supplement, outside the two notebooks.</p>""")
tab(df(V/'notebooks.csv'))
w("""<p>The replay reads the native tiles using saved origins, baseline fields and scales. All candidate measurements agree within relative tolerance 10⁻⁵ and absolute tolerance 10⁻⁷. The 725-plane exploration was verified from its saved outputs and metadata without another full scan. This is a reproducibility check using shared functions. It cannot detect all implementation biases.</p>
<p>The smaller σ is the larger of one sixth of pooled median peak width and 1/√2 pixel. The larger is twice that. Boxes use the nearest odd diameter from matched variance, minimum three. Equal rounded box sizes can repeat trials. Gaussian uses the listed σ. Median shares the box footprint. CLAHE uses clip 2 at grids 4 and 8 after native scaling. The offset test subtracts interpolated tile P10 and restores the crop median offset. None of these design choices is a proven optimum.</p>
<p>Before accepting any filter, request independently traced inner and outer wall profiles, exterior and uncertain masks, and open and closed channels over consecutive Z sections. Compare width and displacement distributions on held-out fields and count lost links and new bridges. Confirm label specificity, alignment, imaging controls and acceptable physical error with the expert. No biological accuracy or 3D topology is established.</p>""")
paths=sorted(set([*D.rglob('*'),dest,files,*R.glob('notebooks/*_V3.ipynb'),*R.glob('src/*v3.py'),R/'configs/phase1_v3.json',*R.glob('data/raw/*/*.czi')]))
paths=[p for p in paths if p.is_file() or p in [dest,files]]
with files.open('w',newline='',encoding='utf-8-sig') as f:
    c=csv.writer(f);c.writerow(['absolute_path','project_relative_path'])
    for p in paths:c.writerow([str(p),str(p.relative_to(R))])
w('<h2 id="paths">Exact paths</h2>'+link(files,'CSV inventory')+'<ul>')
for p in paths:w('<li><code>'+link(p,str(p))+'</code></li>')
w('</ul></body></html>')
dest.write_text('\n'.join(out),encoding='utf-8')
for u in re.findall('(?:src|href)="([^"]+)"',dest.read_text(encoding='utf-8')):
    if not u.startswith('#'):assert (V/u).is_file(),u
print('PASS',len(paths),'files',len(list(V.glob('*.png'))),'supplemental figures')

