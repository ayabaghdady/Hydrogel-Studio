"""Assemble the offline review. No annotation values are used as truth."""
from p2_compare import *
from p2_wide import wide_input
from p2_figures import template,marching_cubes
import html,os,csv
def get(name):return pd.read_csv(T/(name+'.csv'))
def link(p,title):return f'<a href="{os.path.relpath(p,D).replace(chr(92),"/")}">{html.escape(title)}</a>'
def picture(p,title):
    assert p.is_file(),p
    return '<figure><figcaption>'+title+'</figcaption>'+link(p,'').replace('</a>',f'<img alt="{title}" loading="lazy" src="{p.relative_to(D).as_posix()}"></a>')+'</figure>'
def panel(f):return '<div class="table">'+f.round(4).to_html(index=False,border=0)+'</div>'
def extra_figures():
    # Additional registered annotation inputs for context-sensitive cases.
    for m in catalog().itertuples():
        if m.key in ('C2_AF555','C2bis_AF555'):
            a,sp,loc=wide_input(m)
            loc['key']=m.key+'_wide'
            template(a,sp,loc)
        if m.key=='C3_AF555':
            a=v.read_one(m,m.Z//2)
            loc=dict(key=m.key+'_full',x=0,y=0,z=m.Z//2,first=m.Z//2,last=m.Z//2,
                     sha256=hashlib.sha256(a.tobytes()).hexdigest())
            template(a,(m.dy,m.dx),loc)
    f,axes=plt.subplots(2,2,figsize=(11,9),subplot_kw=dict(projection='3d'),layout='constrained')
    for b,method in zip(axes.flat,methods):
        p=extra_dir(method,begin(method))/'wide'/'C2bis_AF555.npz'
        a=np.load(p)['partial']
        assert a.any()
        frac=a.reshape(9,160,4,160,4).mean((2,4))
        verts,faces,_,_=marching_cubes(frac,.5,spacing=(2.95,4*.311962890625,4*.311962890625))
        b.plot_trisurf(verts[:,2],verts[:,1],verts[:,0],triangles=faces,color='#d8923b',lw=0,antialiased=False)
        b.set_box_aspect((1,1,.42));b.view_init(27,-60)
        b.set(title=method,xlabel='X µm',ylabel='Y µm',zlabel='Z µm')
    f.suptitle('Config 2bis   /   Z68–76   •   axially truncated support, uncapped mesh, Z exaggerated')
    show(f,T/'partial.png')
def build():
    extra_figures()
    A=get('pilot');B=get('followup');S=get('synthetic');R=get('adjusted')
    H=get('stability');E=get('extra_stress');W=get('wide')
    out=[];w=out.append
    w("""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Hydrogel | representative segmentation review</title>
<style>body{font:16px/1.6 system-ui;color:#162e3e;background:#f4f7f6;max-width:1220px;margin:auto;padding:3%}nav{background:#12384b;padding:15px;display:flex;flex-wrap:wrap;gap:15px}a{color:#006d68}nav a{color:white}h1,h2,h3{line-height:1.2}h1{font-size:2.5em}h2{border-top:3px solid #188c82;padding-top:1em;margin-top:1.8em}aside,figure,details{background:white;border:1px solid #d6e0dd;padding:1em;margin:1em 0}aside{border-left:6px solid #d48e3d}img{width:100%;height:auto}summary,figcaption{font-weight:650;cursor:pointer}.table{overflow:auto}table{font:14px system-ui;white-space:nowrap;border-collapse:collapse}td,th{padding:7px;border-bottom:1px solid #d7ddde;text-align:right}th{background:#dcece9}code{overflow-wrap:anywhere}small{color:#466674}li{margin:6px 0}</style>
<body id="top"><small>PHASE 02 &nbsp; / &nbsp; REPRESENTATIVE PILOT &nbsp; / &nbsp; EXPERT REVIEW</small>
<h1>Which openings survive a change of method?</h1>
<aside><b>Hold full processing.</b> The central Config 2 opening appears across all four follow-up methods. Its measured extent and divisions are conditional on contrast, repair and field size. The brightfield interpretation fails visually. No real ground truth, real accuracy, porosity or final morphometry is available.</aside>""")
    w('<nav>'+''.join(f'<a href="#{k}">{k}</a>' for k in catalog().key)+'<a href="#volume">3D</a><a href="#validation">Validation</a><a href="#paths">Files</a></nav>')
    w("""<p>Click a figure to open the PNG. Expand a method for the evidence map, inferred barrier, enclosed candidates, alternative polarity and uncertainty. All acquisition data come from native CZI files. Phase 1 candidate masks never serve as labels. Representative positions were selected using the earlier review and are development cases.</p>
<h3>What each branch measures</h3><ul>
<li><b>A, linear.</b> Compare native, Bilateral 1 and reversed native signal. Remove the interpolated 4 × 4 tile P10 field shared over Z. Smooth in physical coordinates. Clip the top 0.05% for the decision, apply the method and test closure at 1.5σ with a minimum 2σ core radius. The mask is a barrier hypothesis. The inverse branch tests low rather than high barrier intensity. Bright and dark interpretations can both be wrong.</li>
<li><b>B, weak signal.</b> After the open-rim failures in A, test log compression with the Phase 1 noise scale, 3σ closing and a 6σ minimum core radius. Compare no closing and no bilateral. The adaptive control was developed on the same examples. It is not a held-out result. Use the matched A native versus inverse cases for polarity comparisons.</li>
<li>Spatial σ and bilateral range come from Phase 1 middle-tile measurements. These are reused across a field and slab, not assumed optimal. Bilateral acts on XY planes. The subsequent derivatives, hysteresis, histogram, connectivity and distance flooding operate in XYZ for volumes. No Config 1 volume exists.</li>
<li>High signal is a proposed wall. Low signal alone is insufficient. Residual 4/6-connected space is the network hypothesis. The mask named accessible includes contact with any face. Side access remains unresolved. Axial-only contact yields a partial object. Full enclosure requires no face contact and sufficient core radius. Weak evidence, inferred repairs and non-enclosed residuals are flagged. An enclosure that changes with repair needs review. Very small bodies can be lost. The mask complement can include exterior and unstained material.</li>
<li>Sobel and Canny use physical gradient NMS, then intensity-supported ridge reconstruction. Canny adds 8/26-neighbor hysteresis at 0.4 times the high cut. Otsu uses one 1024-bin decision per field or block. Watershed grows strong signal into connected weaker evidence, then uses physical distances and marker saddle suppression. Flooding uses face adjacency, with physical units in the topography. The 2D distance approximation uses OpenCV's five-pixel stencil. The 3D transform uses the measured spacing directly.</li></ul>""")
    parms=[]
    for m in catalog().itertuples():
        sig,k,col,med=profile(m)
        parms.append(dict(channel=m.key,dx=m.dx,dz=m.dz,peak=m.peak,sigma_um=sig,bilateral_px=k,range_DN=col,median_px=med))
    w(panel(pd.DataFrame(parms)))
    notes=['Do not count these shapes. Teal spans bright interiors and the shadowed spaces can become gold. Compare reversed contrast and confirm the shadow direction with a registered reference.','Check whether DsRed stains the material, an interface or fluid. A rim and a diffuse gradient may coexist. Inspect weak sections and compare the unpartitioned enclosure with Watershed divisions.','The same central candidate is visible in all four B overlays. The small A enclosures missed most of it. Review the weak rim, the lower tip and the range of boundary locations. A similar area across methods is not validation.','Check gaps in the left rim, possible protrusions and the 2.95 µm axial step. A wide partial object can be visible even when the small block yields no body.','This crop cuts through the dominant structure. Its absence from the enclosure map is a field-size failure. Inspect the full-plane comparison below. The A block at Z185–197 lies largely inside a dark area and is invalid for counting.']
    for index,m in enumerate(catalog().itertuples()):
        k=m.key
        w(f'<h2 id="{k}">{m.config} · {m.channel} · Z{m.Z//2}</h2><a href="#top">Overview</a><aside>{notes[index]}</aside>')
        w(picture(T/(k+'.png'),'Common native field • follow-up B'))
        w(link(v.OUT/'validation'/(k+'_points.png'),'Phase 1 expert points on the uncropped field')+' · '+link(D/'expert'/'2D'/k/'native.tif','Registered native crop'))
        g=B[(B.key==k)&(B['mode']=='2D')]
        w(panel(g[['method','variant','added_pct','closed_pct','instances','changed_vs_unbridged_pct']]))
        w('<details><summary>Linear A, both polarities and matched bilateral</summary>'+panel(A[(A.key==k)&(A['mode']=='2D')][['method','variant','wall_pct','closed_pct','instances','accessible_pct']])+'</details>')
        for method in methods:
            p=bundle(method,begin(method))/'2D'/k
            w('<details><summary>'+method+' • masks and labels</summary>'+picture(p/'panel.png','B evidence and uncertainty • alternative is A inverse')+link(p/'review.npz','Compressed masks')+'</details>')
    w('<h2 id="volume">Three-dimensional checks</h2>')
    w("""<p>All four B methods returned zero fully enclosed bodies on the three 13-plane blocks. A rejected Config 3 interior block is retained under pilot.csv. A common follow-up moved that block to the wall and increased lateral context in Config 2. Inspect XY, XZ and YZ at the same native coordinates for each method. Mesh views average 4 × 4 lateral samples and exaggerate Z. They visualize barrier support only. No surfaces were derived from rendered JPEGs.</p>""")
    w(panel(B[(B['mode']=='3D')&(B.variant=='review')][['key','method','first','last','width','wall_pct','accessible_pct','closed_pct','partial_pct']]))
    for method in methods:
        w('<details><summary>'+method+' • three orthogonal stacks and reconstructions</summary>')
        for k in catalog().key[2:]:w(picture(bundle(method,begin(method))/'3D'/k/'panel.png',k))
        w('</details>')
    w('<h3>Wider slabs and the full Config 3 section</h3><p>Two 640 × 640 × 9 tests change depth and field together. The Config 2 opening still reaches a side. Config 2bis contains partial support only. Config 3 Z191 has zero retained B candidates in the crop, yet full-plane Otsu yields two. The lateral footprint drives the enclosure decision.</p>')
    w(panel(W[['method','key','first','last','partial_pct','instances','partial_instances']]))
    w(panel(get('full')[['method','closed_pct','instances','added_pct']]))
    for method in methods:w(picture(extra_dir(method,begin(method))/'additional.png',method+' • context test'))
    w(picture(T/'partial.png','Open support in the wider Config 2bis block'))
    e=extra_dir('Watershed',begin('Watershed'))
    w(picture(e/'neck_review.png','Watershed partitions before and after the conservative neck test'))
    w(panel(pd.read_csv(e/'neck_review.csv')))
    w('<p>The 68 partial labels share one connected support. With a 12σ prominence threshold one remains. Requiring a saddle below half the smaller peak and a resolvable lobe also leaves one. This is a sensitivity test. Expert confirmation is needed before accepting any split. The distance-probe table counts fragments that lose side access after erosion, not bodies.</p>')
    w('<h2 id="validation">Controlled validation</h2>')
    w(picture(T/'benchmark.png','Synthetic shape tests with known union and instance references'))
    w(panel(get('benchmark')))
    w("""<p>All six shapes have equal weight. Analytic circular, elliptical, elongated, irregular, touching and connected references use Config 2 sampling and separate lobe IDs at the midpoint. The 3D targets are their volumetric counterparts. These are simplified controls. Signal reversal is supplied for designated polarity tests. Touching and connected are synthetic conventions. The same image and target hashes were checked across all four methods for A. B uses the same deterministic generator. The radius control lowers B’s minimum from 6σ to 2σ. This improves mean synthetic volume Dice but retains bias.</p>
<p>The 1 µm tolerance can grant several predicted samples credit near a single reference. HD95 uses the larger directed 95th percentile and omits undefined cases. Dice/IoU use the exact binary union. Instance matching requires IoU strictly above 0.5. Panoptic quality sums matched IoUs over half the total true and predicted count. Split/merge flags use any overlap. Negative size bias means underestimated area or volume. A 1.00 tolerant score can coexist with large error. The follow-up B drops the elongated volume across methods. Compare the lower radius check. Sobel and Canny can coincide after shared ridge reconstruction despite differing edge evidence.</p>""")
    w(picture(T/'conditions.png','2D transformations • averaged across shapes'))
    w('<p>Separate stress cases use 0.61 rad rotation, (2.2, −1.6) µm displacement, 0.78 scale, illumination gradient, reduced contrast, Gaussian and Poisson perturbations. Base images include modest Gaussian noise. The single settings are not invariance proofs.</p>')
    for method in methods:w('<details><summary>'+method+' synthetic IDs</summary>'+picture(begin(method)/'phantoms.png','Known binary geometry and individual labels')+'</details>')
    w(picture(T/'stability.png','Real-image stability against each method’s own clean reference'))
    w('<p>Unannotated native wall stability is not accuracy. The native experiment uses five shared 256² wall-rich tiles and seeds 42 and 43. Empty–empty overlaps are undefined. Salt and pepper use the effective detector ceiling. The next table measures synthetic B Dice for the connected phantom averaged across methods, two 2D seeds and one 3D seed. Median is an impulse control only.</p>')
    w(panel(E.groupby(['dim','kind','rate']).dice.mean().unstack().reset_index()))
    w('<h2 id="paths">Review files</h2>'+link(D/'expert/README.md','Blank annotation pack and class definitions')+' · '+link(D/'paths.csv','All absolute paths'))
    w('<p>Use the registration JSON and original CZI metadata. In NPZ files, wall is the inferred barrier, its Boolean complement is the full network hypothesis, region is retained enclosure, partial denotes axial truncation and labels contains proposed local IDs. The entered class and instance templates are never read as biological labels. Raw data and historical outputs remain separate.</p>')
    for p in sorted(T.glob('*.csv')):w('<p>'+link(p,p.name)+'</p>')
    for p in sorted((root/'notebooks').glob('*segmentation_V3.ipynb')):w('<p>'+link(p,p.name)+'</p>')
    w('</body></html>')
    (D/'index.html').write_text('\n'.join(out),encoding='utf-8')
    paths=set(p for p in D.rglob('*') if p.is_file())|{D/'paths.csv'}|set((root/'src').glob('p2_*.py'))|set((root/'notebooks').glob('*segmentation_V3.ipynb'))|{root/'configs/phase2_v3.json',root/'src/run_phase2_v3.py',root/'src/phase1_v3.py',root/'configs/phase1_v3.json'}
    with (D/'paths.csv').open('w',encoding='utf-8-sig',newline='') as fp:
        c=csv.writer(fp);c.writerow(['absolute','relative'])
        for p in sorted(paths):c.writerow([p,p.relative_to(root)])
    print(len(paths),'paths')
if __name__=='__main__':build()

