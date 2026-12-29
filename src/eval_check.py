"""Final readback, provenance and paired trial checks."""
from eval_metrics import *
def verify():
    rows=[];links=[]
    for job in jobs2:
        path=directory(job);j,i=job
        k=fields[j]['key'];m=cat[k]
        with np.load(path/'case.npz') as data:
            st=data['native'];truth=data['truth']
            if i<0:
                assert set(np.unique(truth))==set(range(10))
                assert np.array_equal(data['binary'],truth>0)
                assert not np.any((truth>0)&(data['partial']|data['exterior']))
                assert np.array_equal(np.array(Image.open(path/'instances.png')),truth)
            else:
                x,y,z=map(int,(data['x'],data['y'],data['z']))
                assert np.array_equal(st,stack(m,z)[:,y:y+512,x:x+512])
            rec={a:data[a].item() for a in ('z','x','y','peak','dx','seed')}
        maxdelta=0
        for r in rates:
            rng=np.random.default_rng(rec['seed']*100+r)
            no=st.copy()
            for a in no:
                idx=rng.choice(a.size,round(a.size*r/100),replace=False)
                a.flat[idx]=rng.integers(2,size=len(idx))*m.peak
            for mode,b in [('raw',no),('median',median(no))]:
                with np.load(path/f'{mode}{r}.npz') as f:
                    assert all(f[method].shape==truth.shape for method in alg)
                    mid=len(st)//2
                    rmse=cv2.norm(st[mid],b[mid],cv2.NORM_L2)/np.sqrt(truth.size)
                    if rmse:maxdelta=max(maxdelta,abs(float(f['db'])-20*np.log10(m.peak/rmse)))
                    else:assert np.isinf(f['db'])
        assert maxdelta<1e-7
        rows.append(dict(case=path.name,key=k,source=m.source,dz=m.dz,sha=hashlib.sha256(st.tobytes()).hexdigest(),peak_error_db=maxdelta,noise=params[k]['noise'],sigma_um=params[k]['sigma'],min_count=st.min(),max_count=st.max(),**rec))
        Image.open(path/'plate.jpg').verify()
        links.append(f'<a href="{path.name}/plate.jpg">{path.name}</a>')
    pd.DataFrame(rows).to_csv(E/'manifest.csv',index=False)
    d=pd.read_csv(E/'scores.csv')
    assert (d.tp+d.fp==d['count']).all() and (d.tp+d.fn==d.ref_count).all()
    assert (d.tp30>=d.tp).all() and (d.tp>=d.tp70).all()
    for c in d.columns:
        if c.startswith('err_'):
            key=c[4:];base=d['ref_'+key]
            np.testing.assert_allclose((d[key]-base).abs()/base.replace(0,np.nan).abs(),d[c],atol=1e-8,equal_nan=True)
    (E/'index.html').write_text("""<!doctype html><meta charset="utf-8"><title>Hydrogel | Detection audit</title>
<style>body{margin:4% auto;max-width:1060px;background:#102331;color:#fafafa;font:17px/1.6 system-ui}a{color:#69dfc8;padding:8px;display:inline-block}img{width:100%}h2{color:#ffc977}</style>
<h1>Detection accuracy and stability</h1><a href="REPORT.md">Report</a><a href="clean.csv">Synthetic summary</a><a href="critical.csv">Critical PSNR</a><a href="scores.csv">All comparisons</a>
<h2>Native review</h2>Teal shared, gold Physical02 only, blue Physical03 only. Orange marks other hypotheses. Violet indicates frame connection. No independent truth.<a href="review.jpg"><img src="review.jpg"></a>
<h2>Individual cases</h2>Synthetic matched predictions in green, unmatched predictions in red, missed reference outlines in blue. Native overlays show predictions only.<p>"""+' '.join(links)+"""</p><h2>Synthetic accuracy</h2><img src="accuracy.png"><img src="measurement.png">""",encoding='utf8')
    print(len(rows),len(d),'all checks passed')
if __name__=='__main__':verify()
