"""Confirm frozen assets and all paired input hashes, collect default results."""
from studio.def_tables import *
import hashlib,json
def finish():
    frozen=json.loads((F/'frozen.json').read_text())
    for p,d in frozen.items():
        assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==d,p
    for p in [*Path('studio').glob('def_*.py'),*Path('studio').glob('bt_*.py'),*Path('studio').glob('qa_*.py'),*[Path('studio')/(s+'.py') for s in ('app','workstation','backend','production','science','final_engine','volume','stack_view')]]:
        frozen[str(p)]=hashlib.sha256(p.read_bytes()).hexdigest()
    (F/'release_lock.json').write_text(json.dumps(frozen,indent=2))
    t=pd.read_csv(F/'classical.csv')
    assert len(t)==2900
    for g in ['unseen','native']:
        df=pd.read_csv(F/f'{g}_images.csv')
        if g=='native':
            for key,sub in df[(df.rate==0)&(df['mode']=='auto')].groupby('key'):
                for method,z in [('Sobel',0),('Canny',0),('Watershed',0),('Otsu',0)]:
                    z=dict(C2_AF555=112,C2bis_AF555=82,C3_AF555=359).get(key,0)
                    assert sub[sub.method==method].iloc[0].mask_hash==t[(t.method==method)&(t.key==key)&(t.z==z)].iloc[0].sha256,(key,method)
        d=pd.read_csv(F/f'{g}_scores.csv')
        chosen=d[(d.method=='Modular')&(d.key=='ALL')]
        print(g,chosen[['mode','rate','precision','recall','f1','iou','mean_boundary_f1','mean_input_db','mean_db','mean_err_count']].round(4).to_string(index=False))
        c=pd.read_csv(F/f'{g}_critical.csv')
        c=c[c.method=='Modular']
        q=c.assign(first=c.psnr.where(c.status.str.startswith('observed')),baseline=c.status.eq('baseline'),incomplete=c.valid.lt(7))
        q.groupby(['mode','metric']).agg(draws=('valid','size'),gaps=('incomplete','sum'),already_over=('baseline','sum'),observed=('first','count'),median_input_db=('first','median'),min_input_db=('first','min'),max_input_db=('first','max')).to_csv(F/f'{g}_crossings.csv')
        selected=df[(df.method=='Modular')&(df['mode']=='auto')].sort_values('f1')
        print(selected[['key','rate','rep','scene','f1','iou']].head(3).to_string(index=False))
if __name__=='__main__':finish()
