"""Directional bracketing is evidence of material context, not a specimen annotation."""
from studio.stack_view import global_ids
from studio.production import *
def domain(k):
    m=cat[k];p=paths(k);done=p/'domain.json'
    if done.exists():return
    while not (p/'checked.json').exists():
        check();time.sleep(3)
    g=dict(np.load(p/'graph.npz'))
    first=np.full((m.Y,m.X),m.Z,'int16');last=np.full_like(first,-1)
    for z in range(m.Z):
        check()
        wall=np.load(p/f'local{z}.npy',mmap_mode='r')==0
        first[(first==m.Z)&wall]=z;last[wall]=z
    totals=np.zeros(7,'int64')
    x=np.arange(m.X);y=np.arange(m.Y)[:,None]
    thumb=[]
    for z in range(m.Z):
        check();dst=p/f'domain{z}.png'
        if dst.exists():v=cv2.imread(str(dst),-1)
        else:
            ids=global_ids(p,z,g)
            wall=ids==0
            x0=wall.argmax(1)[:,None];x1=m.X-1-wall[:,::-1].argmax(1)[:,None]
            y0=wall.argmax(0);y1=m.Y-1-wall[::-1].argmax(0)
            hits=((z>first)&(z<last)).astype('B')
            hits+=((x>x0)&(x<x1)&wall.any(1)[:,None])
            hits+=((y>y0)&(y<y1)&wall.any(0))
            v=g['state'][ids]
            v[(v==3)&(hits==3)]=5
            v[(v==3)&(hits==0)]=6
            # Pixelwise X-chord length in lateral samples. Censor unbounded runs.
            changes=np.diff(np.pad((~wall).astype('b'),((0,0),(1,1))),axis=1)
            yy,lo=np.where(changes==1);hi=np.where(changes==-1)[1]
            chord=np.zeros((m.Y,m.X+1),'i')
            length=(hi-lo)*((lo>0)&(hi<m.X))
            np.add.at(chord,(yy,lo),length);np.add.at(chord,(yy,hi),-length)
            thickness=np.cumsum(chord[:,:-1],axis=1,dtype='i').astype('uint16')
            for name,img in [('chord',thickness),('domain',v)]:
                tmp=p/f'{name}{z}.part.png'
                assert cv2.imwrite(str(tmp),img,[cv2.IMWRITE_PNG_COMPRESSION,1])
                os.replace(tmp,p/f'{name}{z}.png')
        totals+=np.bincount(v.ravel(),minlength=7)
        thumb.append(v[::16,::16].copy())
    assert totals.sum()==m.X*m.Y*m.Z
    rawfile(p/'context.npy',np.stack(thumb))
    d=dict(zip(['material','enclosed','unresolved','truncated','network','bracketed_open','possible_exterior'],(totals/totals.sum()).tolist()))
    done.write_text(json.dumps(d));print(k,d,flush=True)
if __name__=='__main__':
    for k in list(cat)[2:]:domain(k)
