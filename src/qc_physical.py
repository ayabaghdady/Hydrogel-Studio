"""Run physical Sobel variant in an isolated output directory."""
import qc_volume as volume
from qc_native import *
if __name__=='__main__':
    volume.Q=Q/'physical'
    for m in v.catalog().itertuples():
        if m.Z>1:
            p=calibrate(sample(m,0)[0],m)
            volume.real3(m,p)
            volume.check_synth(m,p)

