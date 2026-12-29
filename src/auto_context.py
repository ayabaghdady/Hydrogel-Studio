"""Additional full-XY check at only five development planes. No re-selection on stress fields."""
from auto_methods import *
def enclosed(rel,cut):
    l,n=nd.label(rel<=cut)
    frame=core.frame_ids(l,[0,1]);sizes=np.bincount(l.ravel())
    ids=np.ones(len(sizes),bool);ids[frame]=False;ids[0]=False
    return l*ids[l],sizes
def persist(a,m):
    p=params[m.key];z=smooth(a,p)*(-1 if m.key=='C1_Bright' else 1);cut=core.threshold_otsu(z)
    labels,sizes=enclosed(z,cut)
    # Nested superlevel barriers. A strict majority match at both extremes cannot be shared.
    tighter,tight_counts=enclosed(z,cut-.2*abs(cut))
    wider,wide_counts=enclosed(z,cut+.2*abs(cut))
    stable=np.zeros_like(sizes,bool)
    candidates=np.zeros_like(sizes,bool)
    for k,sl in enumerate(nd.find_objects(labels),1):
        if not sl or sizes[k]*m.dx**2<np.pi*(p['width_um']/2)**2:continue
        candidates[k]=True
        patch=labels[sl]==k
        lo=tighter[sl][patch].max()
        children=np.unique(tighter[sl][patch]);children=children[children>0]
        parent=wider[sl][patch].max()
        if parent and children.size and max(tight_counts[children])>.5*sizes[k] and sizes[k]>.5*wide_counts[parent]:stable[k]=True
    return labels*candidates[labels],labels*stable[labels],(z<=cut)&(labels==0)
def run():
    rows=[];panel=Image.new('RGB',(960,5*254),'#18212e');pen=ImageDraw.Draw(panel)
    for r,t in enumerate(fields):
        m=cat[t['key']];a=v.read_one(m,t['z']);x,y=t['x'],t['y']
        sl=np.s_[y:y+1024,x:x+1024]
        l,stable,op=persist(a,m)
        crop,cstable,cop=persist(a[sl],m)
        rec=(stable[sl]>0)&cop
        n=lambda x:np.count_nonzero(np.unique(x))
        rows.append(dict(name=t['name'],z=t['z'],crop=n(crop),crop_stable=n(cstable),full=n(l),full_stable=n(stable),recovered_from_crop_open=n(stable[sl][rec]),recovered_px=rec.sum(),largest_stable_px=np.bincount(stable.ravel())[1:].max(initial=0)))
        np.savez_compressed(D/(t['key']+'_context.npz'),labels=l,persistent=stable,open_network=op)
        gray=np.uint8(np.clip((a.astype(float)-t['lo'])/(t['hi']-t['lo']),0,1)*255)
        orig=np.repeat(gray[...,None],3,-1)
        im=orig.copy();im[stable>0]=im[stable>0]*.45+[5,129,130];im[(l>0)&(stable==0)]=[225,135,36]
        tile=Image.fromarray(im);ImageDraw.Draw(tile).rectangle((x,y,x+1023,y+1023),outline='white',width=4)
        tile.save(D/(t['key']+'_context.png'))
        center=orig[sl].copy();center[cstable>0]=center[cstable>0]*.45+[5,129,130]
        for j,(img,s) in enumerate([(Image.fromarray(orig),m.key),(tile,'Full field'),(Image.fromarray(center),'Crop alone'),(Image.fromarray(im[sl]),'Crop in context')]):
            img.thumbnail((236,225));panel.paste(img,(240*j,254*r+24));pen.text((240*j+2,254*r+2),s,fill='white',font_size=14)
        print(rows[-1],flush=True)
    pd.DataFrame(rows).to_csv(D/'context.csv',index=False);panel.save(D/'context.png')
if __name__=='__main__':run()
