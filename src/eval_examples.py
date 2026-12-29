from eval_metrics import *
from PIL import ImageDraw
def examples():
    # Keep blind native crops separate from prediction sheets.
    out=E/'blind_native';out.mkdir(exist_ok=True)
    for job in [(0,0),(1,0),(2,1),(3,2),(4,2)]:
        path=directory(job)
        with np.load(path/'case.npz') as data:
            for j,a in enumerate(data['native']):
                Image.fromarray(a).save(out/f'{path.name}_{j-len(data["native"])//2:+d}.png')
    p=E/'C1_Bright_sim1'
    with np.load(p/'case.npz') as data:
        a=data['native'][0];gt=data['truth'];seed0=int(data['seed'])
    n=len(gt)
    sheet=Image.new('RGB',(n*4,(n+42)*4),'#172736');draw=ImageDraw.Draw(sheet)
    for row,(mode,r) in enumerate([('raw',0),('raw',5),('median',5),('median',30)]):
        rng=np.random.default_rng(seed0*100+r);b=a.copy()
        idx=rng.choice(b.size,round(b.size*r/100),replace=False);b.flat[idx]=rng.integers(2,size=len(idx))*4095
        if mode=='median':b=cv2.medianBlur(b,3)
        rgb=np.repeat((b//16).astype('B')[...,None],3,axis=-1)
        def add(i,t,pic):
            x=i*n;y=row*(n+42);sheet.paste(Image.fromarray(pic),(x,y+42));draw.text((x+10,y+8),t,fill='white',font_size=18)
        add(0,f'{mode}  {r}%   |   simulated Brightfield',rgb)
        with np.load(p/f'{mode}{r}.npz') as data:
            for idx,k in enumerate(['Watershed','Otsu','Physical02'],1):
                l=data[k];pairs=assign(*overlap(gt,l)[:3],.5)
                hit=np.isin(l,[v for u,v in pairs])
                miss=(gt>0)&~np.isin(gt,[u for u,v in pairs])
                pic=rgb.copy()
                pic[miss]=[66,151,255];pic[(l>0)&~hit]=[245,92,66];pic[hit]=[38,191,129];pic[core.surface(miss)]=[55,175,255]
                add(idx,f'{k}   TP {len(pairs)}   FP {len(np.unique(l))-1-len(pairs)}   FN {9-len(pairs)}',pic)
    sheet.save(E/'noise_examples.jpg',quality=92)
if __name__=='__main__':examples()
