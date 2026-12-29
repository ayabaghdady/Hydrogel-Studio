"""Recompute changed probes only under frozen calibration."""
from v4_review import *
import v4_noise as noise,v4_context as context
def run():
    noise.Q=R
    noise.best=locked()
    (R/'stress').mkdir(exist_ok=True)
    if not (R/'noise_done.json').exists():noise.main()
    checkpoint('noise_done',[R/'critical.csv',R/'impulse.csv'])
    context.D=R
    context.settings=locked
    context.save=lambda rows,name:table(name,rows)
    context.main()
    checkpoint('context_done',[R/'volumes.csv',R/'planes.csv',*R.glob('*AF555_*.npz')])
if __name__=='__main__':run()


