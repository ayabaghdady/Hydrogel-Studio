from paired_review_check import *
from PIL import ImageFont
def load(name):
    t=next(t for t in meta if t['name']==name)
    d=json.loads(next((root/'data/annotations').glob(name+'_review_*.json')).read_text())
    c,b=decode(d,t)
    a=tifffile.imread(ML/'native'/(name+'.tif'))
    return c,b,Image.fromarray(np.uint8(np.clip((a.astype(float)-t['lo'])/(t['hi']-t['lo']),0,1)*255)).convert('RGB')
a,i,A=load('C1_Bright_0')
b,j,B=load('C1_DsRed_0')
conf=((a==1)&(b==2))|((a==2)&(b==1))
large=sorted(parts(conf),key=lambda p:-p[1])[:3]
print(large)
sheet=Image.new('RGB',(960,640))
for k,im in enumerate([A,B]):
    ar=np.array(im)
    ar[conf]=[255,50,80]
    tile=Image.fromarray(ar)
    d=ImageDraw.Draw(tile)
    for x,y,s in [(390,186,'Bright 2'),(468,920,'DsRed 9')]+[((x0+x1)//2,(y0+y1)//2,str(n)) for n,(_,_,x0,y0,x1,y1,_) in enumerate(large,1)]:
        d.rectangle((x-65,y-65,x+65,y+65),outline='yellow',width=3)
        d.text((x-60,y-64),s,fill='yellow',stroke_width=2,stroke_fill='black',font_size=22)
    tile.save(out/('conflicts_'+str(k)+'.png'))
    sheet.paste(tile.resize((320,320)),(320*k,0))
for k,name in enumerate(['C2_AF555_0','C2bis_AF555_0','C3_AF555_0']):
    im=Image.open(out/(name+'.png'))
    sheet.paste(im.resize((320,320)),(320*k,320))
    with np.load(H/(name+'.npz')) as file:
        strip=Image.new('RGB',(3072,1024));strip.paste(im)
        for t,method in enumerate(['Otsu','Watershed'],1):
            l=file[method+'_labels'];sizes=np.bincount(l.ravel());sizes[0]=0
            ar=np.array(im);mask=l>0
            ar[mask]=ar[mask]*.45+np.array([60,210,255])*.55
            ar[l==sizes.argmax()]=[255,200,30]
            strip.paste(Image.fromarray(ar),(1024*t,0))
        strip.save(out/(name+'_compare.png'))
sheet.save(out/'overview.png')
