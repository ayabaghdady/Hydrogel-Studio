"""Independent shell generation on physical coordinates with axial phase offset."""
from v4_review import *
def shell(p,w,dim,mode):
    sp=np.array([p['dz'],p['dx'],p['dx']][-dim:])
    size=[int(np.ceil(v/s)) for v,s in zip([20,28,40][-dim:],sp)]
    # common grid divisor for background correction
    size=[(n+3)//4*4 for n in size]
    grid=np.ogrid[tuple(slice(0,n) for n in size)]
    y,x=[(u-n/2+.24)*s for u,n,s in zip(grid[-2:],size[-2:],sp[-2:])]
    z=(grid[0]-size[0]/2+.37)*sp[0] if dim==3 else 0
    d=np.sqrt((abs(x)-5.25)**2+(y*1.15)**2+z*z)-6
    if mode=='open':d=np.where((abs(y)<1.5)&(x>0)&(abs(z)<1.5),-1,d)
    t=((d<=0)*(1+(x>0).astype(int))).astype('uint16')
    if mode=='open':t[:]=0
    a=nd.gaussian_filter(((d>0)&(d<=w)).astype('f'),.39/sp)
    if mode=='shade':a*=1+.55*x/20
    a=950+21000*a+np.random.default_rng(855).normal(0,230,a.shape)
    return a.astype('f'),t,sp
def main():
    rows=[]
    for key in ['C2_AF555','C2bis_AF555']:
        p=params[key]
        for dim in ([2,3] if key=='C2_AF555' else [3]):
            for mode,w in [('base',1.45),('thin',.9),('thick',2.9),('open',1.45),('shade',1.45)]:
                a,t,sp=shell(p,w,dim,mode)
                for m,f in locked().items():
                    probes={'main':{}}
                    if mode=='base':
                        probes.update(tails=dict(localize=False),blur=dict(scale=2),no_radius=dict(radius=0),closing=dict(gap=1.5),floor=dict(grid=1),low=dict(factor=.95*f),high=dict(factor=1.05*f),median={},bilateral={})
                        if m in methods[:2]:probes['gradient']=dict(grad_factor=1.5)
                        if m=='Watershed':
                            for n in cfg['neck_grid']:
                                for k in (1,3):probes[f'neck{n}_marker{k}']=dict(marker=k,neck=n)
                    for tag,kw in probes.items():
                        b=prepare(a,p,tag if tag in ['median','bilateral'] else 'raw')
                        r=segment(b,p,m,**dict({'factor':f},**kw))
                        z=old.validate(r,t,sp)
                        rows.append(dict(key=key,dim=dim,method=m,mode=mode,probe=tag,width=w,closed=r['region'].sum(),partial=r['partial'].sum(),seeds=r['seeds'],**z))
            table('challenge',rows)
            print(key,dim,len(rows))
if __name__=='__main__':main()
