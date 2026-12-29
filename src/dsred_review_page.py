"""Visual guide for the original draft. Numbers are component references only."""
from check_dsred_draft import *
from PIL import ImageFont
def font(n):return ImageFont.truetype('arial.ttf',n)
def tag(img,x,y,s,c='white'):
    draw=ImageDraw.Draw(img);draw.text((x,y),s,font=font(19),anchor='mm',fill=c,stroke_width=3,stroke_fill='#0d1829')
def main():
    pic=Image.fromarray(rgb)
    for r in rows:
        k=r['component']
        yy,xx=nd.maximum_position(nd.distance_transform_edt(labels==k))
        tag(pic,xx,yy,'R'+str(k),'#ffed50' if r['frame'] else 'white')
    probes=[(370,196,'A'),(437,359,'B'),(860,655,'C'),(287,768,'D'),(878,329,'E')]
    for x0,y0,k in probes:
        ImageDraw.Draw(pic).ellipse((x0-20,y0-20,x0+20,y0+20),outline='#ff4796',width=3)
        tag(pic,x0,y0,k)
    pic.save(D/'review.png')
    out=Image.new('RGB',(960,5*210),'#132537')
    for j,(xx,yy,k) in enumerate(probes):
        for i,img in enumerate([native,rgb]):
            tile=Image.fromarray(img).crop((xx-100,yy-67,xx+100,yy+67)).resize((300,201),Image.Resampling.NEAREST)
            out.paste(tile,(305*i,210*j))
        tag(out,780,210*j+90,f'{k}   ({xx}, {yy})')
        tag(out,780,210*j+124,['Unreviewed structure','Irregular rim','Dark band','Material extent','Check small gap'][j])
    out.save(D/'details.png')
    flags=[]
    for r in rows:
        k=r['component'];u=labels==k
        hole=nd.binary_fill_holes(u)&~u
        rr=nd.binary_dilation(u)&~u
        flags.append(dict(**r,unreviewed_inside=int((hole&(a==0)).sum()),material_inside=int((hole&(a==2)).sum()),unreviewed_neighbor_px=int((rr&(a==0)).sum()),material_neighbor_px=int((rr&(a==2)).sum())))
    pd.DataFrame(flags).to_csv(D/'review_components.csv',index=False)
    print([(r['component'],r['unreviewed_inside']) for r in flags if r['unreviewed_inside']])
    picks={'C1_Bright_0':(370,196,'Pair bright center and dark rim with DsRed. Check uneven illumination.'),'C2_AF555_0':(619,474,'Review the complete oblong candidate, including the faint rim at (700,517).'),'C2bis_AF555_0':(740,550,'Review the bounded-looking structure and rim near (810,653) at coarse Z spacing.'),'C3_AF555_0':(535,500,'Inspect both long arcs. Mark truncation, open paths and unknown exterior.')}
    atlas=Image.new('RGB',(1024,1110),'#132537')
    for j,(name,(xx,yy,txt)) in enumerate(picks.items()):
        r=meta[meta.name==name].iloc[0]
        u=tifffile.imread(ML/'native'/(name+'.tif'))
        c=Image.fromarray(np.uint8(255*np.clip((u.astype(float)-r.lo)/(r.hi-r.lo),0,1))).convert('RGB').resize((512,512))
        xx/=2;yy/=2
        ImageDraw.Draw(c).ellipse((xx-16,yy-16,xx+16,yy+16),outline='yellow',width=2)
        ox=j%2*512;oy=j//2*555;atlas.paste(c,(ox,oy+43));tag(atlas,ox+256,oy+21,name+'   Z'+str(r.z))
    atlas.save(D/'next.png')
    def img(f):return f'<img src="{f}.png" alt="{f}">'
    swatches=' '.join(f'<span style="border-left:14px solid rgb{tuple(map(int,colors[i]))}">{names[i]} {int(counts[i]["pixels"]):,}</span>' for i in range(1,5))
    html=f"""<!doctype html><meta charset="utf-8"><title>DsRed • draft check</title>
<style>body{{margin:auto;max-width:1070px;background:#f7fafb;color:#142f40;font:17px/1.53 system-ui;padding:3%}}img{{width:100%;margin-top:12px}}span{{padding:4px 10px;background:white;display:inline-block}}td,th{{padding:6px;border:1px solid #d5e0e5}}table{{border-collapse:collapse}}a{{color:#006661}}h2{{border-top:2px solid teal;padding-top:.7em}}</style>
<h1>Config 1 DsRed • AB draft review</h1>
<p>Source and brush encoding passed. Biological adjudication is outstanding. No predictions or model fitting were used. <a href="../../annotate.html">Open editor</a> and select Resume draft. Save the revision under a new filename.</p>
<p>{path.name} • {len(runs):,} sorted, nonoverlapping runs. Crop origin (720,516), zero-based channel 1, Z0. 1024², 12-bit values in uint16, {m.dx:.8f} µm per XY pixel. All 1,048,576 values match the CZI. The annotation editor PNG exactly matches its native display stretch, 1475–2855 DN. Grayscale outside marks is unreviewed.</p>
{swatches}{img('comparison')}
<p><a href="original.png">Original stretch</a> · <a href="overlay.png">Full-resolution overlay</a> · <a href="classes.tif">Draft semantic TIFF</a> · <a href="instances.tif">Draft ID TIFF</a> · <a href="checks.json">Checks</a></p>
{df.round(4).to_html(index=False,na_rep='—')}
<p>Marked 362,419 pixels (34.563%). Every interior pixel has ID zero. No positive ID exists. Four- and eight-neighbor labeling each find 14 discrete painted patches. R-numbers below are navigation aids, never assigned instance IDs. Yellow names indicate contact with the crop edge.</p>
<h2>Review locations • local XY</h2>{img('review')}{img('details')}
<p>A is a visually distinct unreviewed structure. Confirm its identity or leave it unreviewed. At B and C examine the space between cyan and orange. Leave it excluded for sparse review or delineate the complete boundary for morphometry. At D check the broad material stroke against dim intermediate tissue. At E check for a small missed pixel or gap. Do not fill automatically. Mark uncertainty explicitly with class 4 if unresolved. See <a href="review_components.csv">patch bounds and neighboring pixels</a>.</p>
<p>R7, R13 and R14 touch the crop boundary. Keep visible confirmed interior labels, leave ID zero unless a complete parent image and agreed protocol establish identity. Other patches may also be incomplete. Assign unique positive IDs only to fully reviewed bodies. The editor assigns IDs during painting, so repaint the intended class 1 pixels with the chosen ID. ID zero is valid for semantic-only annotations.</p>
<h2>Smallest next coverage pass</h2>
<p>Revise the DsRed draft first. Review these four additional fields to represent each missing modality once. Circles are navigation prompts. No label is implied. Source coordinates are relative to the field, zero-based.</p>{img('next')}
<ul>"""+''.join(f'<li><b>{k}</b> ({x0},{y0}) • {q}</li>' for k,(x0,y0,q) in picks.items())+"""</ul>
<p>In each field mark confident interiors and material where visible, including bright and faint examples. Add class 3 only at anatomically supported exterior. If none exists obtain a specimen-margin acquisition. Treat uncertainty as excluded. If these views are unresolved, add C2bis_AF555_1 at Z119 and C3_AF555_1 at Z316 for depth variability. Never force a class. Four added fields provide coverage only.</p>
<h2>Training and evaluation restrictions</h2>
<p>This draft can support a two-class development experiment after label review. The strong DN overlap and interleaving of texture and lighting require spatial features. No validated third class, completeness or instance reference is present. Select eligible pixels only after approval with classes in 1, 2, 3. Do not use integer ID as a class or model feature.</p>
<p>Keep all current fields in development. Channel pairs, overlapping tiles, variants, adjacent slices and feature halos stay in one specimen group. Quarantine Config 2, 2bis and 3 together until provenance resolves their relationship. Do not pool Brightfield and fluorescence blindly. For an independent three-way design obtain separate specimens for development, model selection and locked testing with each modality represented. A single specimen per group is only a design minimum, insufficient for precise estimates. Use additional independent specimens for uncertainty. Fit data-driven preprocessing and normalization on training groups, select hyperparameters on validation groups, open the test set once. Dense held-out masks and reviewed complete IDs are needed for recall, count, geometry and instance metrics. Keep Sobel, Canny, Otsu and Watershed independent, then compare RF and separate hybrids on the same references. Full stacks require separately validated Z annotations. Report unresolved and truncated cases explicitly.</p>
<p>Existing feature previews store only a central patch. Recompute complete registered maps before sampling reviewed labels. The previous empty-directory audit is historical and cannot be rerun unchanged now that drafts exist. No old file was altered.</p>"""
    (D/'index.html').write_text(html,encoding='utf8')
    for link in re.findall('(?:src|href)="([^"]+)"',html):assert (D/link).is_file()
    for f in D.glob('*.png'):
        with Image.open(f) as im:im.verify()
    stamp(D,'checkpoint',[path,Path(__file__),root/'src/check_dsred_draft.py',*[f for f in D.iterdir() if f.name!='checkpoint.json']])
if __name__=='__main__':main()
