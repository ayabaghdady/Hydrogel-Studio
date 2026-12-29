from studio.qa_runs import *
from studio.volume import measure as vol
import phys_measure
from studio.associate import Q
from matplotlib.figure import Figure
def verify():
    phys_measure.test()
    s=np.array([2.95,.311962890625,.311962890625]);lab=np.zeros((13,32,41),'i');lab[1:12,3:27,5:35]=1
    t=vol(lab,s).iloc[0];z,y,x=s*[11,24,30]
    assert np.allclose([t.volume_um3,t.surface_um2,t.x_um,t.y_um,t.z_um],[z*y*x,2*(x*y+y*z+x*z),19.5*s[2],14.5*s[1],6*s[0]])
    print('volume',t.volume_um3,t.surface_um2)
    y,x=np.indices((241,241))
    rows=[]
    for a,b,ang in [(60,60,0),(60,32,0),(60,32,35),(60,11,120)]:
        u=np.deg2rad(ang);p=x-120;q=y-120
        mask=((p*np.cos(u)+q*np.sin(u))/a)**2+((q*np.cos(u)-p*np.sin(u))/b)**2<=1
        r=morphology(mask.astype('i'),.5)[0].iloc[0]
        from scipy.special import ellipe
        per=2*a*ellipe(1-(b/a)**2)
        assert np.allclose([r.x_um,r.y_um,r.circularity,r.aspect,r.ellipse],[60,60,4*np.pi*r.area/r.perimeter**2,r.a/r.b,np.pi*r.a*r.b])
        assert abs(r.a-a*.5)<.5 and abs(r.b-b*.5)<.5
        if a!=b:assert abs((r.angle_deg-ang+90)%180-90)<1
        rows.append(dict(a=a*.5,b=b*.5,angle=ang,fit_a=r.a,fit_b=r.b,fit_angle=r.angle_deg,area=r.area,true_area=np.pi*a*b/4,perimeter=r.perimeter,true_perimeter=per,error_perimeter=abs(r.perimeter/per-1)))
    pd.DataFrame(rows).to_csv(A/'analytical.csv',index=False)
    m=pd.read_csv(V/'coverage.csv');h=pd.read_csv(D/'sections.csv')
    assert np.allclose(h.eccentricity,np.sqrt(1-(h.b/h.a)**2)) and np.allclose(h.circularity,4*np.pi*h.area/h.perimeter**2)
    assert np.allclose(h.aspect,h.a/h.b)
    cent=[]
    for row in m.itertuples():
        path=D/row.key/f'section{row.z}.npz'
        assert hashlib.sha256(path.read_bytes()).hexdigest()==row.sha256
        with np.load(path) as f:
            a=unpack(f,'instances');state=unpack(f,'state')
        j,i=np.nonzero(state==1);l=a[j,i]
        assert len(l)==row.px
        if len(l):
            ids,num=np.unique(l,return_counts=True)
            tab=h[(h.key==row.key)&(h.z==row.z)].sort_values('id').copy()
            assert np.array_equal(ids,tab.id) and np.array_equal(num,tab.px)
            tab['centroid_x_um']=np.bincount(l,weights=i)[ids]*row.dx/num
            tab['centroid_y_um']=np.bincount(l,weights=j)[ids]*row.dx/num
            tab['center_offset_um']=np.hypot(tab.centroid_x_um-tab.x_um,tab.centroid_y_um-tab.y_um)
            cent.append(tab)
    tab=pd.concat(cent);tab.to_csv(A/'centroids.csv',index=False)
    print('verified',len(m),len(tab),tab.center_offset_um.describe())
    for name in ['gaps.png','events.png','walls.png','flanks.csv','singleton.csv']:
        shutil.copy2((OUT/'targeted_review' if name=='gaps.png' else V)/name,A/name)
    for k in list(cat)[2:]:shutil.copy2(Q/k/'linked.png',A/f'{k}_linked.png')
    shutil.copy2(Q/'tracks.csv',A/'tracks.csv')
    scores=pd.read_csv(ROOT/'results/modular_audit/scores.csv')
    g=pd.read_csv(ROOT/'results/modular_audit/gates.csv')
    g.merge(scores[scores.method=='measured'],on=['key','z']).to_csv(A/'gates.csv',index=False)
    for k,z in list(g[['key','z']].itertuples(index=False,name=None))+[('C3_AF555',358),('C3_AF555',359),('C3_AF555',360),('C2bis_AF555',2)]:
        p=D/k
        with np.load(p/f'section{z}.npz') as f:
            a=unpack(f,'instances');v=unpack(f,'state')
        raw=np.load(p/f'in{z}.npz')['raw']
        png(A/f'{k}_{z}_original.png',raw)
        png(A/f'{k}_{z}_review.png',overlay(raw,a*(v==1),state=v,tab=h[(h.key==k)&(h.z==z)]))
    (A/'verified.json').write_text(json.dumps(dict(planes=len(m),sections=len(tab),surface=t.surface_um2,volume=t.volume_um3)))
if __name__=='__main__':verify()
