"""AF555 full-plane weak-wall hypotheses. Do not repair gaps or impose shape."""
from auto_context import *
def run():
    rows=[];panel=Image.new('RGB',(4*270,3*300),'#152335');pen=ImageDraw.Draw(panel)
    for i,t in enumerate(fields[2:]):
        m=cat[t['key']];p=params[m.key];z=t['z']
        a=v.read_one(m,z)
        s=p['sigma']/m.dx
        sm=nd.gaussian_filter(a.astype('f'),s)
        # Native signal cut based on positive, background-subtracted contrast.
        sig=sm-nd.uniform_filter(sm,2*round(12*s)+1)
        high=core.threshold_otsu(sig)
        lower=np.median(sig)+3*1.4826*np.median(np.abs(sig-np.median(sig)))
        gray=np.uint8(np.clip((a.astype(float)-t['lo'])/(t['hi']-t['lo']),0,1)*255)
        out={}
        for j,frac in enumerate([1.,.67,.33,0.]):
            cut=lower+frac*(high-lower)
            wall=core.follow(sig>cut,sig>high,np.ones((3,3),bool))
            ids,sizes=enclosed(wall.astype('f'),.5)
            good=sizes*m.dx**2>=np.pi*(p['width_um']/2)**2
            good[0]=False
            l=ids*good[ids]
            out['body'+str(j)]=l;out['weak'+str(j)]=wall&(sig<=high)
            maxarea=np.bincount(l.ravel())[1:].max(initial=0)
            rows.append(dict(name=t['name'],fraction=frac,cut_DN=cut,wall=wall.mean(),weak=out['weak'+str(j)].mean(),enclosed=(l>0).mean(),n=np.count_nonzero(np.unique(l)),largest_px=maxarea))
            im=np.repeat(gray[...,None],3,-1);im[l>0]=im[l>0]*.45+[8,130,130];im[out['weak'+str(j)]]=[249,152,42]
            x,y=j*270,i*300;pen.text((x+4,y+3),f'{m.key}  {cut:.0f} DN',fill='white',font_size=15)
            panel.paste(Image.fromarray(im).resize((268,268)),(x,y+25))
        np.savez_compressed(D/(m.key+'_weak.npz'),**out)
    panel.save(D/'weak.png');pd.DataFrame(rows).to_csv(D/'weak.csv',index=False)
if __name__=='__main__':run()
