"""Post-gate full-XY diagnosis of broad walls on thin-section fluorescence."""
from auto_context import *
def run():
    rows=[];panel=Image.new('RGB',(1080,900),'#142432');pen=ImageDraw.Draw(panel)
    for i,t in enumerate(fields[2:]):
        m=cat[t['key']];p=params[m.key];z=t['z']
        st=np.stack([v.read_one(m,h) for h in range(z-1,z+2)]).astype('f')
        s=p['sigma']/m.dx;w=np.exp(-.5*(m.dz/p['width_um'])**2)
        u=nd.gaussian_filter((st[1]+w*(st[0]+st[2]))/(1+2*w),2*s)
        med=np.median(u);mad=1.4826*np.median(np.abs(u-med))
        gray=np.uint8(np.clip((st[1]-t['lo'])/(t['hi']-t['lo']),0,1)*255)
        out={}
        for j,k in enumerate([2,3,4,6]):
            cut=med+k*mad
            l,sizes=enclosed(u,cut)
            selected=sizes*m.dx**2>=np.pi*(p['width_um']/2)**2;selected[0]=False
            ids=l*selected[l];out['k'+str(k)]=ids
            rows.append(dict(name=m.key,k=k,cut=cut,wall=(u>cut).mean(),fraction=(ids>0).mean(),n=np.count_nonzero(np.unique(ids)),largest_px=np.bincount(ids.ravel())[1:].max(initial=0)))
            rgb=np.repeat(gray[...,None],3,-1);rgb[ids>0]=rgb[ids>0]*.45+[5,129,130]
            x,y=j*270,i*300;pen.text((x+4,y+3),m.key+f'    +{k} MAD   {cut:.0f} DN',fill='white',font_size=14)
            panel.paste(Image.fromarray(rgb).resize((268,268)),(x,y+26))
        np.savez_compressed(D/(m.key+'_signal.npz'),**out)
    panel.save(D/'signal.png');pd.DataFrame(rows).to_csv(D/'signal.csv',index=False)
if __name__=='__main__':run()
