import csv
from pathlib import Path
base=Path('results/detection_audit')
out=base/'consolidated'
out.mkdir(exist_ok=True)
names={'Sobel':'Sobel','Canny':'Canny','Otsu':'Otsu','Watershed':'Watershed','RF':'Supervised Random Forest','Semi2':'Semi-supervised Random Forest','Hybrid':'Hybrid','Physical02':'Physical02','Physical03':'Physical03'}
methods=list(names)
metrics=['precision','recall','f1','iou']
rates=[0,1,5,10,20,30,50]
rows=[];delta=[]
html=['''<!doctype html><meta charset="utf-8"><title>Hydrogel | Detection audit</title><style>
body{max-width:1180px;margin:auto;padding:2%;font:16px/1.5 system-ui;color:#172c40}nav{position:sticky;top:0;background:#fff;padding:12px 0;border-bottom:1px solid #ccc}a{color:#006d71;margin-right:15px}table{width:100%;border-collapse:collapse;font-size:14px;font-variant-numeric:tabular-nums}td,th{text-align:right;padding:6px;border-bottom:1px solid #dfe6ea}th{background:#16334b;color:white}td:first-child,th:first-child{text-align:left}tr:nth-child(even){background:#f4f7fa}b{color:#00645e}h2,h3{scroll-margin-top:70px}h2{border-top:4px solid #09847f;padding-top:12px}h3{margin-top:30px} @media print{nav{display:none}table{break-inside:avoid}h3{break-after:avoid}}
</style><h1>Hydrogel detection audit</h1><nav><a href="#synthetic">Synthetic accuracy</a><a href="#native">Native stability</a><a href="metrics.csv">All scores</a><a href="differences.csv">ML differences</a></nav>
<p>At every noise level the best classical F1 and IoU exceeded both forests and the hybrid on synthetic truth. The strongest method depends on the metric. No independent biological accuracy was measured.</p>
<p>Values are percentages. P, R and F1 use pooled one-to-one object matches at IoU ≥ 0.50. IoU is the mean pixel overlap over defined fields. N gives the number of fields contributing to IoU. Bold marks the highest score per column. Raw means no added median filter. Median uses 3 × 3, including at 0% noise.</p>''']
def cell(tag,value):return f'<{tag}>{value}</{tag}>'
def table(headers,lines):
    html.append('<table><tr>'+''.join(cell('th',x) for x in headers)+'</tr>')
    for line in lines:html.append('<tr>'+''.join(cell('td',x) for x in line)+'</tr>')
    html.append('</table>')
for domain,file in [('synthetic','noise.csv'),('native','native.csv')]:
    src=list(csv.DictReader((base/file).open()))
    data={(r['method'],r['mode'],int(r['rate'])):r for r in src}
    assert len(data)==len(src)==126
    html.append('<h2 id="'+domain+'">'+('Synthetic accuracy · 15 scenes, 135 objects' if domain=='synthetic' else 'Native stability · 11 CZI crops')+'</h2>')
    if domain=='native':html.append('<p>Each method is compared with its own clean, unfiltered predictions. At zero noise, raw identity is automatic. Both-empty IoU is undefined. Methods can differ in the set of defined crops. High stability cannot establish biological accuracy.</p>')
    for rate in rates:
        lines={k:[names[k]] for k in methods};dl={k:[names[k]] for k in methods[4:7]}
        for mode in ['raw','median']:
            d={k:data[k,mode,rate] for k in methods}
            score=lambda k,q:100*float(d[k][q])
            for k in methods:
                r=d[k]
                vals=[score(k,q) for q in metrics]
                rows.append([domain,rate,mode,names[k],*['%.6f'%v for v in vals],r['defined_iou'],r['images']])
                for q,v in zip(metrics,vals):
                    s=f'{v:.2f}'
                    lines[k].append('<b>'+s+'</b>' if v==max(score(x,q) for x in methods) else s)
                lines[k].append(r['defined_iou'])
            for k in methods[4:7]:
                for comp in methods[:4]+['best classical','mean classical']:
                    diff=[]
                    for q in metrics:
                        v=[score(x,q) for x in methods[:4]]
                        ref=max(v) if comp=='best classical' else sum(v)/4 if comp=='mean classical' else score(comp,q)
                        diff.append(score(k,q)-ref)
                    delta.append([domain,rate,mode,names[k],comp,*['%.6f'%v for v in diff]])
                    if comp=='best classical':dl[k].extend(f'{v:+.2f}' for v in diff)
        html.append(f'<h3>{rate}% impulse noise</h3>')
        heads=[m+' '+q for m in ['Raw','Median'] for q in ['P','R','F1','IoU','N']]
        table(['Method']+heads,lines.values())
        html.append('<p>Difference from the best of Sobel, Canny, Otsu and Watershed for each metric, in percentage points. Positive values favor the listed method.</p>')
        table(['Method']+[x for x in heads if not x.endswith(' N')],dl.values())
for file,header,body in [('metrics.csv',['domain','noise_pct','filter','method','precision_pct','recall_pct','f1_pct','iou_pct','defined_iou','fields'],rows),('differences.csv',['domain','noise_pct','filter','method','reference','precision_pp','recall_pp','f1_pp','iou_pp'],delta)]:
    with (out/file).open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.writer(f);w.writerow(header);w.writerows(body)
(out/'index.html').write_text(''.join(html),encoding='utf8')
print(len(rows),len(delta))
