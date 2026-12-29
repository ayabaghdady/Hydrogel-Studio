"""Index recorded plane exposure. Metadata and historical processing do not constitute an independent test cohort."""
from active_native import *
import csv,re
R=root/'results/physical02'
R.mkdir(exist_ok=True)
def inventory():
    rows=[];missing=[]
    for base in (root/'results').iterdir():
        if not base.is_dir() or base==R:continue
        for path in base.rglob('*.csv'):
            if 'packages' in path.parts or path.stat().st_size>60e6:continue
            try:
                with path.open(encoding='utf-8-sig') as f:
                    rd=csv.DictReader(f);cols=rd.fieldnames or []
                    keys=[k for k in cols if k.lower() in ('z','z0','z1','center_z','z_index','z_slice','zslice','slice','zcenter','first','last')]
                    if not keys:continue
                    seen=set()
                    for rec in rd:
                        for k in keys:
                            try:z=int(float(rec[k]))
                            except Exception:continue
                            seen.add(z)
                    rows.append(dict(file=str(path.relative_to(root)),planes=' '.join(map(str,sorted(seen))),n=len(seen)))
            except Exception:missing.append(str(path))
    pd.DataFrame(rows).to_csv(R/'exposure.csv',index=False)
    used={int(z) for r in rows if r['n']<100 for z in r['planes'].split()}
    print('logged',len(rows),'unreadable',len(missing),'dense',[(r['file'],r['n']) for r in rows if r['n']>=100][:12])
    print('sparse union',sorted(used))
    print('cv',hasattr(cv2,'connectedComponentsWithStats'),hasattr(cv2,'GaussianBlur'))
if __name__=='__main__':inventory()
