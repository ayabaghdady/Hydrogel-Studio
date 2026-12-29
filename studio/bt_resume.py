"""Resolve auto_methods.support wildcard collision without changing frozen detector code."""
import studio.bt_eval as runner
from studio.bt_gate import support
import hashlib,json,sys
def evaluate(job):
    runner.support=support
    runner.evaluate(job)
if __name__=='__main__':
    lock=json.loads((runner.B/'frozen.json').read_text())
    for name,value in lock['sha'].items():
        assert hashlib.sha256(runner.Path('studio/bt_'+name+'.py').read_bytes()).hexdigest()==value
    jobs=[(j,-1) for j in [4,2,3]] if sys.argv[1]=='af' else [(j,h) for h in range(9) for j in range(5)]
    with runner.ProcessPoolExecutor(2) as pool:list(pool.map(evaluate,jobs))
