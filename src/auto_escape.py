"""Weakest straight radial signal path between a selected apparent interior and frame."""
from auto_methods import *
from skimage.morphology import reconstruction
def run():
    m=cat['C3_AF555'];p=params[m.key];z=217
    native=[v.read_one(m,h) for h in (216,217,218)]
    s=p['sigma']/m.dx
    sm=nd.gaussian_filter(native[1].astype('f'),s)
    sig=sm-nd.uniform_filter(sm,2*round(12*s)+1)
    noise=np.median(sig)+3*1.4826*np.median(np.abs(sig-np.median(sig)))
    view=Image.new('RGB',(1100,590),'#122235');pen=ImageDraw.Draw(view)
    rows=[]
    for j,(x,y) in enumerate([(1024,600),(1024,1430)]):
        angles=np.arange(1440)*np.pi/720;dist=np.arange(0,2900)
        coords=np.array([y+np.sin(angles)[:,None]*dist,x+np.cos(angles)[:,None]*dist])
        rays=nd.map_coordinates(sig,coords,order=1,mode='constant',cval=-np.inf)
        idx=rays.max(axis=1).argmin();jmax=rays[idx].argmax()
        Y,X=np.rint(coords[:,idx,jmax]).astype(int)
        rows.append(dict(x=x,y=y,z=z,crossing_x=X,crossing_y=Y,peak_DN=rays[idx,jmax],weak_cut_DN=noise,angle_deg=idx/4))
        for i,a in enumerate([native[1],*native]):
            rgb=np.repeat(np.uint8(np.clip(a.astype(float)*255/11437.425,0,255))[...,None],3,-1)
            im=Image.fromarray(rgb)
            if i==0:
                d=ImageDraw.Draw(im);d.line((x,y,X,Y),fill='yellow',width=6);d.ellipse((x-25,y-25,x+25,y+25),outline='cyan',width=10)
                d.rectangle((X-100,Y-100,X+100,Y+100),outline='yellow',width=9)
                title='Full plane   Z217'
            else:
                im=im.crop((X-100,Y-100,X+100,Y+100));d=ImageDraw.Draw(im)
                d.ellipse((93,93,107,107),outline='yellow',width=1)
                title='Z'+str(215+i)+'   XY '+str((int(X),int(Y)))
            view.paste(im.resize((263,263)),(275*i,295*j+27))
            pen.text((275*i+5,295*j+3),title,fill='white',font_size=15)
    view.save(D/'escape.png');pd.DataFrame(rows).to_csv(D/'escape.csv',index=False)
def seedpoint(x,y,shape):
    a=np.zeros(shape,bool);a[y,x]=True;return a
if __name__=='__main__':run()
