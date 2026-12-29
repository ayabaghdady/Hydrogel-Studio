from studio.def_net import *
from auto_methods import paths
from studio.sel_accept import accept
def predict_all(st,m):
    out={k:l for k,d,l,t,loops in compute(st,m,names+['RF','Hybrid'])}
    for k,d in neural(st,m):
        out[k]=eligible(d['labels'],m.dx,sampling(m)[2])[0]
    return out
def execute(job):
    measure_run('comparison',job,predict_all)
    if job[1]>=9:accept(job)
if __name__=='__main__':
    files=[*[Path('studio/def_'+n+'.py') for n in ('cover','compare','net')],*Path('studio').glob('sel_*.py'),*Path('src').glob('*.py'),weights,F/'policy.txt',paths['RF'],paths['Balanced'],*Path('results/auto01').glob('*_0_lock.json')]
    config={str(p.relative_to(ROOT) if p.is_absolute() else p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    lock=F/'frozen.json'
    if not lock.exists():lock.write_text(json.dumps(config,indent=2))
    assert json.loads(lock.read_text())==config
    with ProcessPoolExecutor(4) as pool:list(pool.map(execute,[(j,h) for h in (9,10,11,-1) for j in range(5)]))
