"""Locked new geometry draws. Vary simulated fluorescent band width only in rendering."""
from studio.qa_runs import *
import types
original=sim.simulate
def generate(j,i):
    # Private simulator parameter dictionary. Native detector and calibration untouched.
    k=list(cat)[j]
    local=dict(original.__globals__)
    p=local['params'];local['params']=dict(p)
    local['params'][k]=dict(p[k],sigma=p[k]['sigma']*([.75,1,1.25][(sim.policy['seed']-71304911)//10000%3]))
    return types.FunctionType(original.__code__,local)(j,i)
def worker(job):
    sim.simulate=generate
    evaluate(job)
if __name__=='__main__':
    files=['studio/qa_runs.py','studio/qa_frozen.py','studio/qa_trial.py','src/final_hold.py','src/eval_metrics.py','src/mod_model.py','src/phys_measure.py','src/final_model.py','src/repair_model.py','studio/science.py']
    f=A/'locked.json'
    cfg=dict(selection='Modular',noise=[0,1,5,10,20,30,50],repeats=2,seed=71304911,scenes=6,threshold=.5,wall_factors=[.75,1,1.25],files={p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in files})
    if not f.exists():f.write_text(json.dumps(cfg,indent=2))
    assert json.loads(f.read_text())==cfg
    with ProcessPoolExecutor(2) as pool:list(pool.map(worker,[(j,h) for h in range(6) for j in range(5)]))
