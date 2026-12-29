from final_full import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
def build():
    df=pd.read_csv(R/'planes.csv')
    assert len(df)==725 and df.status.eq('provisional').all()
    fig,ax=plt.subplots(3,2,figsize=(13,9),layout='constrained')
    for i,(key,m) in enumerate(list(cat.items())[2:]):
        d=df[df.key==key]
        for j,k in enumerate(['objects','occupancy_pct']):
            a=ax[i,j];a.plot(d.z*m.dz,d[k],lw=1.2,color=['#994216','#00756f'][j])
            a.set_title(key+'   •   '+['Candidate sections','Field occupancy (%)'][j]);a.grid(alpha=.22);a.set_xlabel('Depth (µm)')
    fig.savefig(R/'depth.png',dpi=135)
    page="""<!doctype html><meta charset="utf-8"><title>Hydrogel | Native plane atlas</title>
<style>body{background:#101a24;color:#eef6fa;margin:2% auto;max-width:1180px;font:16px system-ui}a{color:#87ebdc;margin-right:15px}button,select{background:#233648;border:1px solid #547080;color:white;padding:9px;border-radius:6px}header{display:flex;flex-wrap:wrap;gap:12px;align-items:center}img{width:100%;max-height:70vh;object-fit:contain;background:black}input{flex:1;accent-color:turquoise}small{color:#ffce85}b{color:#61ece1}</style>
<h2>Hydrogel / native plane atlas &nbsp; <small>Provisional research • 725 planes</small></h2>
<p><a href="REPORT.md">Report</a><a href="morphometry.csv.gz">Morphometry</a><a href="planes.csv">All planes</a><a href="methods.png">Methods</a><a href="depth.png">Depth profiles</a><a href="holdout.jpg">Holdout</a><a href="errors.png">Noise</a></p>
<header><select id="config"></select><button id="back">−</button><input id="plane" type="range" min="0"><button id="forward">+</button><select id="layer"><option value="overlay.jpg">Overlay</option><option value="review.png">QC mask</option></select><strong id="index"></strong></header>
<p id="info"></p><a id="open" target="_blank"><img id="image"></a>
<p><b>Cyan</b> candidate section · Yellow contour · Red unresolved enclosure · Violet frame connection. QC mask shows sub-wall-scale or failed fits in gold, other candidates in teal, unresolved in orange, open in violet and material hypothesis in navy. Click image for native resolution.</p>
<p><a id="m">Class mask</a><a id="o">Measurements</a><a id="c">Labels and contours</a><a id="e">Evidence</a> <a id="q">Uncertain IDs</a> <small>Class PNGs store codes 0–3. They look dark in a standard viewer.</small></p>
<script>
const data=DATA, el=id=>document.getElementById(id), key=el('config'), z=el('plane');
for(const k of [...new Set(data.map(r=>r.key))])key.add(new Option(k,k));
function update(){
 const list=data.filter(d=>d.key===key.value);z.max=list.length-1;
 const r=list[+z.value],p='provisional725/'+r.key+'/z'+String(r.z).padStart(4,'0')+'/';
 el('image').src=el('open').href=p+el('layer').value;
 el('index').textContent='Z '+r.z+' / '+z.max;
 el('info').textContent=r.objects+' candidate sections · '+r.unresolved+' unresolved · '+r.occupancy_pct.toFixed(3)+'% of field · '+r.warning;
 for(const [k,f] of Object.entries({o:'objects.csv',m:'mask.png',c:'geometry.npz',e:'evidence.csv',q:'qc.npz'}))el(k).href=p+f;
}
function reset(){z.max=data.filter(d=>d.key===key.value).length-1;z.value=Math.round(z.max*.57);update()}
el('back').onclick=()=>{z.stepDown();update()};el('forward').onclick=()=>{z.stepUp();update()};el('layer').onchange=update;key.onchange=reset;z.oninput=update;key.value='C2_AF555';reset();
</script>"""
    (R/'index.html').write_text(page.replace('DATA',df[['key','z','objects','unresolved','occupancy_pct','warning']].to_json(orient='records')),encoding='utf8')
if __name__=='__main__':build()
