"""Visual QC layer only. Prediction and all estimates remain frozen."""
from final_full import *
def write_qc(key,z):
    p=loc(key,z)
    for _ in range(900):
        if (p/'done.json').exists():break
        time.sleep(2)
    if (p/'review.png').exists():return
    state=np.array(Image.open(p/'mask.png'))
    labels=np.load(p/'geometry.npz')['labels']
    d=pd.read_csv(p/'objects.csv')
    if len(d):
        flagged=(d.radius_um<params[key]['width_um']/2)|d.a.isna()|d.b.isna()
        lut=np.zeros(int(labels.max())+1,bool)
        lut[d.id[flagged]]=True
        state[lut[labels]]=4
    im=Image.frombytes('P',state.shape[::-1],state.tobytes())
    im.putpalette([28,39,52,21,192,168,242,135,81,132,107,183,250,203,43]+[0]*753)
    im.save(p/'review.png',compress_level=2)
    assert np.array_equal(np.array(Image.open(p/'review.png')),state)
def audit():
    for key,m in cat.items():
        for z in range(m.Z):write_qc(key,z)
        print(key,flush=True)
if __name__=='__main__':audit()
