from auto_context import *
def run():
    rows=[];panel=Image.new('RGB',(4*270,3*300),'#152335');pen=ImageDraw.Draw(panel)
    for i,t in enumerate(fields[2:]):
        m=cat[t['key']];p=params[m.key];z=t['z']
        raw=np.stack([v.read_one(m,h) for h in range(z-1,z+2)]).astype('f')
        s=p['sigma']/m.dx
        w=np.exp(-.5*(m.dz/p['width_um'])**2)
        avg=(raw[1]+w*(raw[0]+raw[2]))/(1+2*w)
        gray=np.uint8(np.clip((raw[1]-t['lo'])/(t['hi']-t['lo']),0,1)*255)
        out={}
        for j,(u,mult) in enumerate([(raw[1],1),(avg,1),(avg,2),(avg,3)]):
            sm=nd.gaussian_filter(u,s*mult)
            sig=sm-nd.uniform_filter(sm,2*round(12*s)+1)
            high=core.threshold_otsu(sig)
            cut=np.median(sig)+3*1.4826*np.median(np.abs(sig-np.median(sig)))
            wall=core.follow(sig>cut,sig>high,np.ones((3,3),bool))
            ids,sizes=enclosed(wall.astype('f'),.5)
            good=sizes*m.dx**2>=np.pi*(p['width_um']/2)**2
            good[0]=False
            l=ids*good[ids]
            out['body'+str(j)]=l;out['wall'+str(j)]=wall
            changes=wall&~out['wall0']
            rows.append(dict(name=t['name'],axial_weight=w if j else 0,sigma_um=mult*p['sigma'],cut_DN=cut,wall=wall.mean(),new_support=changes.mean(),enclosed=(l>0).mean(),n=np.count_nonzero(np.unique(l)),largest_px=np.bincount(l.ravel())[1:].max(initial=0)))
            im=np.repeat(gray[...,None],3,-1);im[l>0]=im[l>0]*.45+[8,129,130];im[changes]=[251,151,35]
            x,y=j*270,i*300;pen.text((x+4,y+3),m.key+('   XY' if j==0 else f'   Z±1   {mult}x'),fill='white',font_size=15)
            panel.paste(Image.fromarray(im).resize((268,268)),(x,y+25))
        np.savez_compressed(D/(m.key+'_axial.npz'),**out)
    panel.save(D/'axial.png');pd.DataFrame(rows).to_csv(D/'axial.csv',index=False)
if __name__=='__main__':run()
