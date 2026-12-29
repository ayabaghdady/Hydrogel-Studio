"""Safety checks for future data preparation. No classifier, fitting or threshold selection."""
from paired_review_check import *
def sparse(path, *, allow_assisted=False):
    """Use one explicitly selected development export. Never pool successive edits."""
    d=json.loads(path.read_text(encoding="utf-8-sig"))
    t=next(r for r in meta if r['name']==d['name'])
    if any(d[k]!=val for k,val in t.items()) or t['role']!='development_only':
        raise ValueError('Metadata mismatch or wrong role')
    c,b=decode(d,t)
    e=d['reviewV2']
    if not allow_assisted and (e['serial'] or e['owner'] or e['decisions']):
        raise ValueError('Keep assisted reviews separate until explicitly approved')
    partial=np.zeros(c.size,bool)
    for start,n in e['partial']:
        if not (0<=start<start+n<=c.size) or partial[start:start+n].any():raise ValueError('Partial bounds')
        partial[start:start+n]=True
    partial=partial.reshape(c.shape)
    if np.any(partial&((c!=1)|(b!=0))):raise ValueError('Partial class')
    # Conservative default. No uncertain, unknown, partial or unresolved interior pixels.
    use=((c==1)&(b>0))|(c==2)|(c==3)
    return c,b,use
def check_split(folds):
    """Only independent acquisition groups may cross roles, even when XY/Z differ."""
    seen={};names=set()
    for role,fields in folds.items():
        for name in fields:
            t=next(r for r in meta if r['name']==name)
            group=cfg['groups'][t['key']]
            if name in names or seen.setdefault(group,role)!=role:raise ValueError('Repeated field or group leakage')
            if role!='development' and t['role']=='development_only':raise ValueError('Development image')
            names.add(name)
if __name__=='__main__':
    for f in (root/'data/annotations').glob('*_review_*.json'):
        c,b,use=sparse(f)
        assert not use[(c==0)|(c==4)].any()
        print(f.name,int(use.sum()))
    for a,b in [('C1_Bright_0','C1_DsRed_0'),('C2_AF555_0','C2_AF555_1'),('C2_AF555_0','C3_AF555_0')]:
        try:check_split({'development':[a],'validation':[b]})
        except ValueError as exc:assert 'leakage' in str(exc)
        else:raise AssertionError('unsafe split')
    print('Blocked all three leakage tests')
